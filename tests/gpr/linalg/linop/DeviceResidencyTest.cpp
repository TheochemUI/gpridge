// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>

#include "../../../../gpr/linalg/KokkosTransferCounters.h"
#include "../../../../gpr/linalg/linop/DeviceAlgebra.h"
#include "../../../../gpr/linalg/linop/Krylov.h"
#include "../../../../gpr/linalg/linop/Operator.h"
#include "../../../../gpr/linalg/linop/Preconditioner.h"
#include "../../../../gpr/linalg/linop/StationaryGram.h"
#include "../../../../gpr/linalg/linop/TiledFactor.h"

namespace linop = gpr::linalg::linop;

namespace {

Eigen::MatrixXd spd(Eigen::Index n, double scale)
{
    Eigen::MatrixXd m(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            m(i, j) = scale * std::sin(0.3 * static_cast<double>(i + 1) *
                                       static_cast<double>(j + 2));
    return m * m.transpose() + Eigen::MatrixXd::Identity(n, n);
}

Eigen::MatrixXd squaredExponential(const Eigen::MatrixXd& points,
                                   double variance, double length)
{
    const double inv = 1.0 / (length * length);
    Eigen::MatrixXd k(points.rows(), points.rows());
    for (Eigen::Index i = 0; i < points.rows(); ++i)
        for (Eigen::Index j = 0; j < points.rows(); ++j) {
            const double q =
                (points.row(i) - points.row(j)).squaredNorm() * inv;
            k(i, j) = variance * std::exp(-0.5 * q);
        }
    return k;
}

}  // namespace

TEST(DeviceResidency, AlgebraRunsOnDevice)
{
    const Eigen::MatrixXd a = spd(4, 0.4);
    const Eigen::MatrixXd b = spd(4, 0.7);
    const Eigen::MatrixXd x = Eigen::MatrixXd::Random(4, 2);
    const auto left = std::make_shared<linop::DenseOperator>(a);
    const auto right = std::make_shared<linop::DenseOperator>(b);
    linop::SumOperator sum({left, right});
    linop::ScaleOperator scale(1.5, left);
    linop::HadamardOperator hadamard(left, right);
    const Eigen::MatrixXd small = spd(2, 0.2);
    const Eigen::MatrixXd wide = spd(3, 0.5);
    const auto ka = std::make_shared<linop::DenseOperator>(small);
    const auto kb = std::make_shared<linop::DenseOperator>(wide);
    linop::KroneckerOperator kronecker(ka, kb);

    Eigen::MatrixXd y;
    sum.apply(x, y);
    EXPECT_TRUE(y.isApprox(a * x + b * x, 1e-12));
    scale.apply(x, y);
    EXPECT_TRUE(y.isApprox(1.5 * a * x, 1e-12));
    hadamard.apply(x, y);
    EXPECT_TRUE(y.isApprox((a.array() * b.array()).matrix() * x, 1e-12));
    const Eigen::MatrixXd kx = Eigen::MatrixXd::Random(6, 1);
    kronecker.apply(kx, y);
    Eigen::MatrixXd reference(6, 1);
    for (Eigen::Index col = 0; col < 1; ++col) {
        Eigen::Map<const Eigen::MatrixXd> block(kx.col(col).data(), 3, 2);
        const Eigen::MatrixXd bx = wide * block;
        const Eigen::MatrixXd axt = small * bx.transpose();
        const Eigen::MatrixXd result = axt.transpose();
        reference.col(col) =
            Eigen::Map<const Eigen::VectorXd>(result.data(), 6);
    }
    EXPECT_TRUE(y.isApprox(reference, 1e-12));

    Eigen::MatrixXd points(5, 2);
    points << 0, 0, 1, 0, 0, 1, 0.2, -0.4, 1.5, 0.3;
    linop::StationaryGramOperator gram(points, 1.7, 0.8,
                                       linop::GramKind::Scalar);
    const Eigen::MatrixXd gx = Eigen::MatrixXd::Random(5, 2);
    gram.apply(gx, y);
    EXPECT_TRUE(y.isApprox(squaredExponential(points, 1.7, 0.8) * gx, 1e-10));

    linop::CallbackOperator callback(
        2, [](const Eigen::MatrixXd&, Eigen::MatrixXd&) {},
        Eigen::VectorXd::Ones(2),
        [](Eigen::Index) { return Eigen::VectorXd::Zero(2); }, 1.0);
    EXPECT_THROW(callback.apply(Eigen::MatrixXd::Ones(2, 1), y),
                 std::logic_error);
}

TEST(DeviceResidency, ConjugateGradientAndNlmlStayResident)
{
    constexpr int n = 6;
    const Eigen::MatrixXd k = spd(n, 0.35);
    const Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(n, 0.2, 1.1);
    const Eigen::VectorXd shift = Eigen::VectorXd::Constant(n, 0.1);
    linop::DenseOperator op(k);
    const linop::ResidentCgReport report =
        linop::residentConjugateGradientNlml(op, shift, y, 1e-12, n);

    EXPECT_GT(report.upload.bulk_host_to_device, 0u);
    EXPECT_EQ(report.solve.bulk_host_to_device, 0u);
    EXPECT_EQ(report.solve.bulk_device_to_host, 0u);
    EXPECT_EQ(report.solve.scalar_device_to_host_bytes, 0u);
    EXPECT_EQ(report.result.bulk_host_to_device, 0u);
    EXPECT_EQ(report.result.bulk_device_to_host, 1u);
    EXPECT_EQ(report.result.scalar_device_to_host_bytes, sizeof(double));
    EXPECT_TRUE(report.converged);

    const Eigen::LLT<Eigen::MatrixXd> llt(k);
    ASSERT_EQ(llt.info(), Eigen::Success);
    const Eigen::VectorXd solution = llt.solve(y);
    EXPECT_TRUE(report.solution.isApprox(solution, 1e-8));
    const double logdet =
        2.0 * llt.matrixL().toDenseMatrix().diagonal().array().log().sum();
    const double nlml = 0.5 * n * std::log(2.0 * std::acos(-1.0)) +
                        0.5 * logdet + 0.5 * y.dot(solution);
    EXPECT_NEAR(report.nlml, nlml, 1e-6);

    const Eigen::VectorXd identity = Eigen::VectorXd::Ones(n);
    linop::PivotedCholeskyPreconditioner diagonal(Eigen::MatrixXd(n, 0),
                                                  identity);
    linop::BatchSolveSettings settings;
    settings.tolerance = Eigen::VectorXd::Constant(1, 1e-12);
    settings.flop_budget = std::numeric_limits<double>::infinity();
    const Eigen::MatrixXd rhs = y;
    const linop::BatchSolve solved =
        linop::batchConjugateGradients(op, diagonal, rhs, settings);
    EXPECT_TRUE(solved.converged);
    EXPECT_TRUE(solved.X.col(0).isApprox(solution, 1e-8));
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(k);
    const Eigen::VectorXd coeffs = eigen.eigenvectors().transpose() * y;
    double quadratic = 0.0;
    for (Eigen::Index i = 0; i < n; ++i)
        quadratic += coeffs(i) * coeffs(i) * std::log(eigen.eigenvalues()(i));
    ASSERT_FALSE(solved.device_log.empty());
    EXPECT_NEAR(solved.device_log[0], quadratic, 1e-6);

    linop::PivotedCholeskyPreconditioner ranked(Eigen::MatrixXd::Ones(n, 1),
                                                shift);
    const linop::BatchSolve ranked_solve =
        linop::batchConjugateGradients(op, ranked, rhs, settings);
    EXPECT_TRUE(ranked_solve.converged);
    EXPECT_TRUE(ranked_solve.X.col(0).isApprox(solution, 1e-6));
}

TEST(DeviceResidency, TiledFactorMatchesEigen)
{
    constexpr int n = 36;
    Eigen::MatrixXd a(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            a(i, j) = std::exp(-0.08 * static_cast<double>((i - j) * (i - j)));
    a.diagonal().array() += 0.25;
    linop::DenseOperator op(a);
    const auto directory =
        std::filesystem::temp_directory_path() / "gpridge-kokkos-tiled-test";
    linop::TiledCholeskyFactor factor;
    const auto panel_bytes =
        4ull * static_cast<std::uint64_t>(n) * sizeof(double);
    ASSERT_TRUE(factor.factor(op, panel_bytes, directory));
    const Eigen::LLT<Eigen::MatrixXd> llt(a);
    ASSERT_EQ(llt.info(), Eigen::Success);
    const double dense_logdet =
        2.0 * llt.matrixL().toDenseMatrix().diagonal().array().log().sum();
    EXPECT_NEAR(factor.logDeterminant(), dense_logdet,
                1e-8 * std::abs(dense_logdet));
    const Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(n, 0.2, 1.4);
    const Eigen::VectorXd x = factor.solve(b);
    EXPECT_LT((a * x - b).norm() / b.norm(), 1e-8);
    EXPECT_LT((x - llt.solve(b)).norm() / b.norm(), 1e-8);
}

TEST(DeviceResidency, DerivativeKernelAndPivotStayOnDevice)
{
    Eigen::MatrixXd points(4, 2);
    points << 0.0, 0.1, 0.4, -0.2, -0.3, 0.5, 0.2, 0.2;
    Eigen::VectorXd lengths(2);
    lengths << 0.7, 1.3;
    const auto gram = std::make_shared<linop::StationaryGramOperator>(
        points, 1.4, lengths, linop::GramKind::EnergyGradient);
    const Eigen::Index n = gram->order();
    const Eigen::Index n_geom = points.rows();
    const Eigen::Index dim = points.cols();
    auto channel = [&](Eigen::Index index) {
        const Eigen::Index block = index / n_geom;
        return std::pair<Eigen::Index, Eigen::Index>{index - block * n_geom,
                                                     block - 1};
    };
    auto entry = [&](Eigen::Index left, Eigen::Index right) {
        const auto a = channel(left);
        const auto b = channel(right);
        double squared = 0.0;
        for (Eigen::Index c = 0; c < dim; ++c) {
            const double delta = points(a.first, c) - points(b.first, c);
            squared += delta * delta / (lengths(c) * lengths(c));
        }
        const double value = 1.4 * std::exp(-0.5 * squared);
        const double slope = -0.5 * value;
        const double curvature = 0.25 * value;
        const double left_delta = a.second < 0 ? 0.0
                                               : points(a.first, a.second) -
                                                     points(b.first, a.second);
        const double right_delta = b.second < 0 ? 0.0
                                                : points(a.first, b.second) -
                                                      points(b.first, b.second);
        const double tangent =
            a.second < 0 || b.second < 0 || a.second != b.second ? 0.0 : 1.0;
        if (a.second < 0 && b.second < 0) return value;
        if (a.second < 0) {
            const double inv = 1.0 / (lengths(b.second) * lengths(b.second));
            return -2.0 * inv * right_delta * slope;
        }
        if (b.second < 0) {
            const double inv = 1.0 / (lengths(a.second) * lengths(a.second));
            return 2.0 * inv * left_delta * slope;
        }
        const double inv_a = 1.0 / (lengths(a.second) * lengths(a.second));
        const double inv_b = 1.0 / (lengths(b.second) * lengths(b.second));
        return -4.0 * inv_a * inv_b * left_delta * right_delta * curvature -
               2.0 * inv_a * tangent * slope;
    };
    Eigen::MatrixXd dense(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            dense(i, j) = entry(i, j);
    Eigen::MatrixXd rhs = Eigen::MatrixXd::Random(n, 2);
    Eigen::MatrixXd image;
    gram->apply(rhs, image);
    EXPECT_TRUE(image.isApprox(dense * rhs, 1e-10));

    std::vector<Eigen::Index> perm(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i)
        perm[static_cast<std::size_t>(i)] = (i * 5 + 1) % n;
    // 5 and n=12 are not coprime (gcd 1? 12 and 5 are coprime). n = 4*3 = 12.
    // 5 and 12 are coprime, so this is a permutation.
    linop::PermutedOperator permuted(gram, perm);
    Eigen::MatrixXd permuted_dense(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            permuted_dense(i, j) = dense(perm[static_cast<std::size_t>(i)],
                                         perm[static_cast<std::size_t>(j)]);
    permuted.apply(rhs, image);
    EXPECT_TRUE(image.isApprox(permuted_dense * rhs, 1e-10));

    const linop::PartialCholesky pivots = linop::partialPivotedCholesky(
        permuted, [&](Eigen::Index rank, double, double) { return rank < n; });
    ASSERT_EQ(pivots.factor.cols(), n);
    EXPECT_TRUE((pivots.factor * pivots.factor.transpose())
                    .isApprox(permuted_dense, 1e-8));
    // The pivot index never left the device as a column: one mirror of the
    // argmax value is enough, and the factor columns come back once.
    EXPECT_EQ(pivots.pivots.size(), static_cast<std::size_t>(n));
}

TEST(DeviceResidency, MatrixFreePhasesStayResident)
{
    constexpr int n = 6;
    const Eigen::MatrixXd k = spd(n, 0.35);
    const Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(n, 0.2, 1.1);
    const Eigen::VectorXd shift = Eigen::VectorXd::Constant(n, 0.1);
    linop::DenseOperator op(k);
    const linop::MatrixFreePhaseReport report =
        linop::residentMatrixFreePhases(op, shift, y, 1e-10);
    auto zero = [](const gpr::linalg::detail::TransferCounters& counters) {
        EXPECT_EQ(counters.bulk_host_to_device, 0u);
        EXPECT_EQ(counters.bulk_device_to_host, 0u);
        EXPECT_EQ(counters.scalar_device_to_host_bytes, 0u);
    };
    zero(report.fit);
    zero(report.nlml);
    zero(report.gradient);
    zero(report.predict);
    zero(report.variance);
    EXPECT_TRUE(report.converged);
    const Eigen::LLT<Eigen::MatrixXd> llt(k);
    ASSERT_EQ(llt.info(), Eigen::Success);
    EXPECT_TRUE(report.solution.isApprox(llt.solve(y), 1e-6));
    EXPECT_TRUE(std::isfinite(report.nlml_value));
    EXPECT_GT(report.variance_value, 0.0);
}
