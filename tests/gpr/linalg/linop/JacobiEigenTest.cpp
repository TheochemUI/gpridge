// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>

#include "../../../../gpr/linalg/linop/JacobiEigen.h"

namespace linop = gpr::linalg::linop;

namespace {

using View = Eigen::Ref<Eigen::MatrixXd>;

// D Q diag(lambda) Q^T D with lambda spanning `decades` and D graded by
// 10^(grade sin(1.7 i)); Q comes from a deterministic sine matrix.
Eigen::MatrixXd graded(int k, double decades, double grade)
{
    Eigen::MatrixXd x(k, k);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j)
            x(i, j) = std::sin(1.3 * i + 0.7 * j * j + 0.11 * i * j);
    const Eigen::MatrixXd q =
        Eigen::HouseholderQR<Eigen::MatrixXd>(x).householderQ();
    Eigen::VectorXd lambda(k);
    Eigen::VectorXd d(k);
    for (int i = 0; i < k; ++i) {
        lambda(i) = std::pow(10.0, -decades * i / (k - 1));
        d(i) = std::pow(10.0, grade * std::sin(1.7 * i));
    }
    const Eigen::MatrixXd a = d.asDiagonal() *
                              (q * lambda.asDiagonal() * q.transpose()) *
                              d.asDiagonal();
    return 0.5 * (a + a.transpose());
}

Eigen::MatrixXd spd(int k, double scale)
{
    Eigen::MatrixXd m(k, k);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j)
            m(i, j) = std::sin(0.3 * (i + 1) * (j + 2));
    return scale * (m * m.transpose() + Eigen::MatrixXd::Identity(k, k));
}

double choleskyLogDet(const Eigen::MatrixXd& a)
{
    const Eigen::LLT<Eigen::MatrixXd> llt(a);
    EXPECT_EQ(llt.info(), Eigen::Success);
    return 2.0 * llt.matrixLLT().diagonal().array().log().sum();
}

}  // namespace

TEST(JacobiEigen, ResolvesAGradedSpectrumThatNeedsMoreThan32Sweeps)
{
    const int k = 256;
    const Eigen::MatrixXd a = graded(k, 32.0, 5.0);

    Eigen::MatrixXd capped = a;
    EXPECT_EQ(linop::cyclicJacobi(View(capped), k, linop::NoEigenvectors{}, 32),
              -1);

    Eigen::MatrixXd b = a;
    const int sweeps = linop::cyclicJacobi(View(b), k);
    ASSERT_GT(sweeps, 32);
    ASSERT_LE(sweeps, linop::kJacobiSweepLimit);
    for (int p = 0; p < k; ++p)
        for (int q = p + 1; q < k; ++q)
            EXPECT_LE(std::abs(b(p, q)),
                      linop::kJacobiTolerance *
                          std::sqrt(std::abs(b(p, p) * b(q, q))));

    Eigen::VectorXd mine = b.diagonal();
    std::sort(mine.data(), mine.data() + k);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> reference(a);
    const double radius = reference.eigenvalues().cwiseAbs().maxCoeff();
    EXPECT_LE((mine - reference.eigenvalues()).cwiseAbs().maxCoeff(),
              1e-12 * radius);
    EXPECT_NEAR(mine.sum(), a.trace(), 1e-12 * radius * k);
}

TEST(JacobiEigen, LogDetRefusesAnUnconvergedSpectrum)
{
    const int k = 48;
    const Eigen::MatrixXd a = spd(k, 1.0);
    Eigen::MatrixXd probe = a;
    const int sweeps = linop::cyclicJacobi(View(probe), k);
    ASSERT_GT(sweeps, 1);

    Eigen::MatrixXd short_run = a;
    EXPECT_TRUE(
        std::isnan(linop::jacobiLogDet(View(short_run), k, sweeps - 1)));

    Eigen::MatrixXd full_run = a;
    const double expected = choleskyLogDet(a);
    EXPECT_NEAR(linop::jacobiLogDet(View(full_run), k), expected,
                1e-10 * std::abs(expected));
}

TEST(JacobiEigen, RotatesAMatrixOfTinyEntries)
{
    const int k = 24;
    const Eigen::MatrixXd a = spd(k, 1e-20);
    Eigen::MatrixXd b = a;
    const int sweeps = linop::cyclicJacobi(View(b), k);
    ASSERT_GT(sweeps, 0);
    double off = 0.0;
    for (int p = 0; p < k; ++p)
        for (int q = 0; q < k; ++q)
            if (p != q) off = std::max(off, std::abs(b(p, q)));
    EXPECT_LE(off, 1e-13 * b.diagonal().cwiseAbs().maxCoeff());

    Eigen::MatrixXd c = a;
    const double expected = choleskyLogDet(a);
    EXPECT_NEAR(linop::jacobiLogDet(View(c), k), expected,
                1e-10 * std::abs(expected));
}

TEST(JacobiEigen, LogDetRefusesANonPositiveEigenvalue)
{
    Eigen::MatrixXd a(2, 2);
    a << 1.0, 2.0, 2.0, 1.0;
    EXPECT_TRUE(std::isnan(linop::jacobiLogDet(View(a), 2)));
}

TEST(JacobiEigen, QuadratureMatchesTheFirstEntryOfTheMatrixLogarithm)
{
    const int k = 12;
    Eigen::MatrixXd t = Eigen::MatrixXd::Zero(k, k);
    for (int i = 0; i < k; ++i) {
        t(i, i) = 2.0 + 0.5 * std::cos(i);
        if (i + 1 < k) t(i, i + 1) = t(i + 1, i) = 0.7 + 0.1 * std::sin(i);
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(t);
    const Eigen::VectorXd logs = eig.eigenvalues().array().log();
    const Eigen::VectorXd row = eig.eigenvectors().row(0).transpose();
    const double expected = row.cwiseAbs2().dot(logs);
    const double expected_squared = row.cwiseAbs2().dot(logs.cwiseAbs2());

    Eigen::MatrixXd a = t;
    Eigen::VectorXd first = Eigen::VectorXd::Unit(k, 0);
    double log_value = 0.0;
    double log_squared = 0.0;
    linop::jacobiLogQuadrature(View(a), k, Eigen::Ref<Eigen::VectorXd>(first),
                               log_value, log_squared);
    EXPECT_NEAR(first.squaredNorm(), 1.0, 1e-13);
    EXPECT_NEAR(log_value, expected, 1e-12);
    EXPECT_NEAR(log_squared, expected_squared, 1e-12);

    Eigen::MatrixXd capped = t;
    Eigen::VectorXd unit = Eigen::VectorXd::Unit(k, 0);
    linop::jacobiLogQuadrature(View(capped), k,
                               Eigen::Ref<Eigen::VectorXd>(unit), log_value,
                               log_squared, 0);
    EXPECT_TRUE(std::isnan(log_value));
    EXPECT_TRUE(std::isnan(log_squared));
}
