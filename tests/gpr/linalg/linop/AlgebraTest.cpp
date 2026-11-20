// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>

#include "../../../../gpr/bo/StationaryKernel.h"
#include "../../../../gpr/linalg/linop/CovarianceSolver.h"
#include "../../../../gpr/linalg/linop/Operator.h"
#include "../../../../gpr/linalg/linop/StationaryGram.h"
#include "../../../../gpr/linalg/linop/TiledFactor.h"

namespace linop = gpr::linalg::linop;

namespace {

Eigen::MatrixXd gram(Eigen::Index rows, Eigen::Index cols, double scale)
{
    Eigen::MatrixXd m(rows, cols);
    for (Eigen::Index i = 0; i < rows; ++i)
        for (Eigen::Index j = 0; j < cols; ++j)
            m(i, j) = scale * std::sin(0.3 * static_cast<double>(i + 1) *
                                       static_cast<double>(j + 2));
    return m * m.transpose() + Eigen::MatrixXd::Identity(rows, rows);
}

Eigen::MatrixXd kronecker(const Eigen::MatrixXd& left,
                          const Eigen::MatrixXd& right)
{
    const Eigen::Index n = left.rows();
    const Eigen::Index m = right.rows();
    Eigen::MatrixXd out(n * m, n * m);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            out.block(i * m, j * m, m, m) = left(i, j) * right;
    return out;
}

double jointReference(const Eigen::MatrixXd& points, double variance,
                      double length, Eigen::Index left, Eigen::Index right)
{
    const Eigen::Index n = points.rows();
    const auto channel = [n](Eigen::Index index) {
        const Eigen::Index block = index / n;
        return std::pair<Eigen::Index, Eigen::Index>{index - block * n,
                                                     block - 1};
    };
    const auto a = channel(left);
    const auto b = channel(right);
    const Eigen::VectorXd delta = points.row(a.first) - points.row(b.first);
    const double scale = 1.0 / (length * length);
    const gpr::bo::SquaredExponential radial(variance);
    const double squared = scale * delta.squaredNorm();
    const double slope = radial.derivative(squared);
    const double curvature = radial.secondDerivative(squared);
    const double left_delta = a.second < 0 ? 0.0 : delta(a.second);
    const double right_delta = b.second < 0 ? 0.0 : delta(b.second);
    const double tangent = a.second >= 0 && a.second == b.second ? 1.0 : 0.0;
    if (a.second < 0 && b.second < 0) return radial(squared);
    if (a.second < 0) return -2.0 * scale * right_delta * slope;
    if (b.second < 0) return 2.0 * scale * left_delta * slope;
    return -4.0 * scale * scale * left_delta * right_delta * curvature -
           2.0 * scale * tangent * slope;
}

}  // namespace

TEST(OperatorAlgebra, SumScaleHadamardAndKroneckerMatchDense)
{
    const Eigen::MatrixXd a = gram(4, 3, 0.7);
    const Eigen::MatrixXd b = gram(4, 2, 0.4);
    const Eigen::MatrixXd c = gram(3, 2, 0.5);
    auto op_a = std::make_shared<linop::DenseOperator>(a);
    auto op_b = std::make_shared<linop::DenseOperator>(b);
    auto op_c = std::make_shared<linop::DenseOperator>(c);
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(4, -0.5, 1.1);

    linop::SumOperator sum({op_a, op_b});
    EXPECT_LT((sum.apply(x) - (a + b) * x).norm(), 1e-12);
    EXPECT_LT((sum.diagonal() - (a + b).diagonal()).norm(), 1e-12);
    EXPECT_LT((sum.apply(x) - (a + b).transpose() * x).norm(), 1e-12);

    linop::ScaleOperator scaled(1.5, op_a);
    EXPECT_LT((scaled.apply(x) - 1.5 * a * x).norm(), 1e-12);
    EXPECT_LT((scaled.column(2) - 1.5 * a.col(2)).norm(), 1e-12);

    linop::HadamardOperator hadamard(op_a, op_b, 64);
    const Eigen::MatrixXd product = a.cwiseProduct(b);
    EXPECT_LT((hadamard.apply(x) - product * x).norm(), 1e-12);
    EXPECT_LT((hadamard.diagonal() - product.diagonal()).norm(), 1e-12);
    EXPECT_LT((hadamard.apply(x) - product.transpose() * x).norm(), 1e-12);

    linop::KroneckerOperator kron(op_a, op_c);
    const Eigen::MatrixXd dense = kronecker(a, c);
    const Eigen::VectorXd z =
        Eigen::VectorXd::LinSpaced(dense.rows(), 0.1, 0.9);
    EXPECT_LT((kron.apply(z) - dense * z).norm(), 1e-10);
    EXPECT_LT((kron.diagonal() - dense.diagonal()).norm(), 1e-12);
    EXPECT_LT((kron.column(5) - dense.col(5)).norm(), 1e-10);
    EXPECT_LT((kron.apply(z) - dense.transpose() * z).norm(), 1e-10);
}

TEST(StationaryGram, ScalarAndJointTilesMatchTheRadial)
{
    Eigen::MatrixXd points(6, 2);
    for (Eigen::Index i = 0; i < points.rows(); ++i) {
        points(i, 0) = 0.2 * static_cast<double>(i);
        points(i, 1) = std::sin(0.4 * static_cast<double>(i));
    }
    constexpr double variance = 1.7;
    constexpr double length = 0.8;
    linop::StationaryGramOperator scalar(points, variance, length,
                                         linop::GramKind::Scalar, 128);
    const gpr::bo::SquaredExponential radial(variance);
    Eigen::MatrixXd dense(points.rows(), points.rows());
    for (Eigen::Index i = 0; i < points.rows(); ++i)
        for (Eigen::Index j = 0; j < points.rows(); ++j) {
            const double q = (points.row(i) - points.row(j)).squaredNorm() /
                             (length * length);
            dense(i, j) = radial(q);
        }
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(points.rows(), -1, 1);
    EXPECT_LT((scalar.apply(x) - dense * x).norm(), 1e-12);
    EXPECT_LT((scalar.diagonal() - dense.diagonal()).norm(), 1e-12);
    EXPECT_LT(scalar.residentBytes(), scalar.logicalGramBytes());

    linop::StationaryGramOperator joint(points, variance, length,
                                        linop::GramKind::EnergyGradient, 96);
    const Eigen::Index order = joint.order();
    Eigen::MatrixXd full(order, order);
    for (Eigen::Index i = 0; i < order; ++i)
        for (Eigen::Index j = 0; j < order; ++j)
            full(i, j) = jointReference(points, variance, length, i, j);
    const Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(order, 0.2, -0.3);
    EXPECT_LT((joint.apply(y) - full * y).norm(), 1e-10);
    EXPECT_LT((joint.diagonal() - full.diagonal()).norm(), 1e-12);
    EXPECT_NEAR(joint.diagonal()(0), variance, 1e-12);
    EXPECT_NEAR(joint.diagonal()(points.rows()), variance / (length * length),
                1e-12);

    // Noise of the matrix order keeps the preconditioned spectrum near one,
    // so two Lanczos probes already meet an objective tolerance of 1e-2.
    const Eigen::VectorXd noise =
        Eigen::VectorXd::Constant(order, static_cast<double>(order));
    auto shifted = std::make_shared<linop::ShiftedOperator>(
        std::make_shared<linop::StationaryGramOperator>(
            points, variance, length, linop::GramKind::EnergyGradient, 96),
        noise);
    Eigen::MatrixXd conditioned = full;
    conditioned.diagonal() += noise;
    Eigen::LLT<Eigen::MatrixXd> llt(conditioned);
    ASSERT_EQ(llt.info(), Eigen::Success);
    linop::KrylovCovarianceSolver solver(shifted, noise);
    linop::KrylovTolerances tolerances;
    tolerances.objective = 1e-2;
    tolerances.gradient = 1e-2;
    ASSERT_TRUE(solver.prepare(y, 0, tolerances,
                               std::numeric_limits<double>::infinity(), 3));
    const Eigen::VectorXd solved = solver.solve(y);
    const double residual = (conditioned * solved - y).norm();
    EXPECT_LE(residual, linop::KrylovCovarianceSolver::residualTolerance(
                            tolerances.objective, noise.minCoeff()));
}

TEST(StationaryGram, JointOrderAboveEightGibibytesStaysATile)
{
    constexpr Eigen::Index geometries = 8200;
    Eigen::MatrixXd points = Eigen::MatrixXd::Zero(geometries, 3);
    linop::StationaryGramOperator joint(points, 1.0, 1.0,
                                        linop::GramKind::EnergyGradient);
    EXPECT_EQ(joint.order(), geometries * 4);
    EXPECT_GT(joint.logicalGramBytes(), 8ull << 30);
    EXPECT_LT(joint.residentBytes(), 64ull << 20);
}

TEST(TiledFactor, PanelCholeskyMatchesEigenAndPlansThePackedCase)
{
    constexpr Eigen::Index n = 36;
    Eigen::MatrixXd a(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            a(i, j) = std::exp(-0.08 * static_cast<double>((i - j) * (i - j)));
    a.diagonal().array() += 0.25;
    linop::DenseOperator op(a);
    const auto directory =
        std::filesystem::temp_directory_path() / "gpridge-tiled-factor-test";
    linop::TiledCholeskyFactor factor;
    const std::uint64_t panel_bytes =
        4ull * static_cast<std::uint64_t>(n) * sizeof(double);
    ASSERT_TRUE(factor.factor(op, panel_bytes, directory));
    EXPECT_LE(factor.residentHighWater(), factor.plan().resident_bytes);
    EXPECT_GT(factor.plan().logical_packed_bytes, factor.residentHighWater());

    Eigen::LLT<Eigen::MatrixXd> llt(a);
    ASSERT_EQ(llt.info(), Eigen::Success);
    const Eigen::MatrixXd lower = llt.matrixL();
    const double dense_logdet = 2.0 * lower.diagonal().array().log().sum();
    EXPECT_NEAR(factor.logDeterminant(), dense_logdet,
                1e-8 * std::abs(dense_logdet));
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 0.2, 1.4);
    const Eigen::VectorXd x = factor.solve(b);
    EXPECT_LT((a * x - b).norm() / b.norm(), 1e-8);
    EXPECT_LT((x - llt.solve(b)).norm() / b.norm(), 1e-8);

    // 45 GiB is the packed factor the ledger measured. The factorization of
    // that order is about 4.5e14 operations, so only the plan is evaluated.
    constexpr std::uint64_t packed_target = 45ull << 30;
    Eigen::Index order = 1;
    while (static_cast<std::uint64_t>(order) *
               (static_cast<std::uint64_t>(order) + 1) / 2 * sizeof(double) <
           packed_target)
        ++order;
    const linop::TiledFactorPlan planned =
        linop::planTiledFactor(order, linop::kDefaultPanelBytes);
    EXPECT_GE(planned.logical_packed_bytes, packed_target);
    EXPECT_LT(planned.resident_bytes * 1000, planned.logical_packed_bytes);
}
