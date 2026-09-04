// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/ConstrainedChartCovariance.h"
#include "../../../gpr/covariance_functions/ManifoldEnergyForceKernel.h"

namespace {

Eigen::VectorXd waterAnchor()
{
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;
    return x;
}

std::shared_ptr<const gpr::geometry::InternalCoordinateChart> makeWaterChart(
    bool redundant)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    std::vector<PrimitiveInternal> primitives = {
        PrimitiveInternal::bond(0, 1),
        PrimitiveInternal::bond(1, 2),
        PrimitiveInternal::angle(0, 1, 2),
    };
    if (redundant) {
        primitives.push_back(PrimitiveInternal::bond(0, 2));
    }
    auto internals = std::make_shared<InternalCoordinateSet>(
        3, std::vector<char>{}, std::move(primitives));
    return std::make_shared<InternalCoordinateChart>(internals, waterAnchor());
}

Eigen::VectorXd rigidTranslation(Eigen::Index dimensions)
{
    Eigen::VectorXd translation = Eigen::VectorXd::Zero(dimensions);
    for (Eigen::Index atom = 0; atom < dimensions / 3; ++atom) {
        translation.segment<3>(3 * atom) << 0.2, -0.3, 0.4;
    }
    return translation;
}

Eigen::MatrixXd spdLatent(Eigen::Index rank)
{
    Eigen::MatrixXd factor(rank, rank);
    for (Eigen::Index i = 0; i < rank; ++i) {
        for (Eigen::Index j = 0; j < rank; ++j) {
            factor(i, j) = 0.4 + 0.15 * static_cast<double>(i + 1) +
                           0.07 * static_cast<double>(j + 1);
        }
    }
    return factor * factor.transpose() +
           0.25 * Eigen::MatrixXd::Identity(rank, rank);
}

}  // namespace

TEST(ConstrainedChartCovarianceTest, ProjectLatentIsNKqNT)
{
    const auto chart = makeWaterChart(false);
    const gpr::ConstrainedChartCovariance constrained(chart);
    const Eigen::MatrixXd& N = chart->tangentBasis();
    const Eigen::MatrixXd K_q = spdLatent(chart->rank());

    const Eigen::MatrixXd K = constrained.projectLatent(K_q);

    EXPECT_EQ(constrained.tangentBasis().data(), N.data());
    EXPECT_TRUE(K.isApprox(N * K_q * N.transpose(), 1.0e-13));
}

TEST(ConstrainedChartCovarianceTest, OffManifoldDirectionsHaveZeroPriorVariance)
{
    const auto chart = makeWaterChart(true);
    const gpr::ConstrainedChartCovariance constrained(chart);
    const Eigen::MatrixXd K_q = spdLatent(chart->rank());
    const Eigen::MatrixXd K = constrained.projectLatent(K_q);
    const Eigen::Index dimensions = constrained.ambientDimension();
    const Eigen::MatrixXd normal =
        Eigen::MatrixXd::Identity(dimensions, dimensions) -
        chart->tangentProjector();

    const Eigen::VectorXd translation = rigidTranslation(dimensions);
    EXPECT_TRUE((K * translation).isZero(1.0e-11));
    EXPECT_NEAR(constrained.ambientVariance(K_q, translation), 0.0, 1.0e-12);

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(normal, Eigen::ComputeThinU);
    ASSERT_GT(svd.rank(), 0);
    for (Eigen::Index col = 0; col < svd.rank(); ++col) {
        const Eigen::VectorXd off = svd.matrixU().col(col);
        EXPECT_TRUE((K * off).isZero(1.0e-11)) << col;
        EXPECT_NEAR(constrained.ambientVariance(K_q, off), 0.0, 1.0e-12) << col;
        EXPECT_NEAR(off.dot(K * off), 0.0, 1.0e-12) << col;
    }
}

TEST(ConstrainedChartCovarianceTest, TangentDirectionsKeepLatentVariance)
{
    const auto chart = makeWaterChart(false);
    const gpr::ConstrainedChartCovariance constrained(chart);
    const Eigen::MatrixXd K_q = spdLatent(chart->rank());
    const Eigen::VectorXd q =
        Eigen::VectorXd::LinSpaced(chart->rank(), 0.3, 1.1);
    const Eigen::VectorXd v = constrained.liftLatent(q);

    EXPECT_NEAR(constrained.ambientVariance(K_q, v), q.dot(K_q * q), 1.0e-12);
    EXPECT_TRUE(v.isApprox(chart->tangentBasis() * q, 1.0e-13));
}

TEST(ConstrainedChartCovarianceTest, SandwichIsSymmetricPositiveSemidefinite)
{
    const auto chart = makeWaterChart(true);
    const gpr::ConstrainedChartCovariance constrained(chart);
    const Eigen::MatrixXd K =
        constrained.projectLatent(spdLatent(chart->rank()));

    EXPECT_TRUE(K.isApprox(K.transpose(), 1.0e-12));
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(K);
    ASSERT_EQ(eigensolver.info(), Eigen::Success);
    const double roundoff = std::numeric_limits<double>::epsilon() * K.norm() *
                            static_cast<double>(K.rows());
    EXPECT_GE(eigensolver.eigenvalues().minCoeff(), -roundoff);
    EXPECT_NEAR(eigensolver.eigenvalues().tail(chart->rank()).sum(), K.trace(),
                1.0e-10);
}

TEST(ConstrainedChartCovarianceTest, IsotropicAmbientIsScalarTimesProjector)
{
    const auto chart = makeWaterChart(false);
    const gpr::ConstrainedChartCovariance constrained(chart);
    constexpr double k = 2.25;
    const Eigen::MatrixXd K = constrained.isotropicAmbient(k);

    EXPECT_TRUE(K.isApprox(k * chart->tangentProjector(), 1.0e-13));
    EXPECT_TRUE(K.isApprox(
        k * chart->tangentBasis() * chart->tangentBasis().transpose(),
        1.0e-13));
}

TEST(ConstrainedChartCovarianceTest, KroneckerFieldIsBlkdiagNTimesKq)
{
    const auto chart = makeWaterChart(false);
    const gpr::ConstrainedChartCovariance constrained(chart);
    Eigen::MatrixXd scalar(2, 2);
    scalar << 1.4, 0.3, 0.3, 0.8;
    const Eigen::MatrixXd K = constrained.kroneckerAmbient(scalar);
    const Eigen::Index dimensions = constrained.ambientDimension();
    const Eigen::MatrixXd P = chart->tangentProjector();

    ASSERT_EQ(K.rows(), 2 * dimensions);
    EXPECT_TRUE(K.block(0, 0, dimensions, dimensions)
                    .isApprox(scalar(0, 0) * P, 1.0e-13));
    EXPECT_TRUE(K.block(0, dimensions, dimensions, dimensions)
                    .isApprox(scalar(0, 1) * P, 1.0e-13));
    EXPECT_TRUE(K.block(dimensions, dimensions, dimensions, dimensions)
                    .isApprox(scalar(1, 1) * P, 1.0e-13));
}

TEST(ConstrainedChartCovarianceTest, RedundantPrimitivesDoNotEnlargeRange)
{
    const auto nonredundant = makeWaterChart(false);
    const auto redundant = makeWaterChart(true);
    ASSERT_EQ(nonredundant->rank(), redundant->rank());

    const gpr::ConstrainedChartCovariance constrained(redundant);
    const Eigen::MatrixXd K =
        constrained.projectLatent(spdLatent(redundant->rank()));
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(K, Eigen::ComputeThinU);
    EXPECT_EQ(svd.rank(), redundant->rank());
    EXPECT_TRUE(K.isApprox(
        redundant->tangentProjector() * K * redundant->tangentProjector(),
        1.0e-11));
}

TEST(ConstrainedChartCovarianceTest, AnchorManifoldForcePriorIsJidlingSandwich)
{
    const auto chart = makeWaterChart(false);
    constexpr double magnitude = 2.0;
    constexpr double length = 0.5;
    const gpr::ManifoldEnergyForceKernel kernel(chart, magnitude, length);
    Eigen::MatrixXd anchor(1, waterAnchor().size());
    anchor.row(0) = waterAnchor().transpose();
    const Eigen::Index dimensions = anchor.cols();
    Eigen::MatrixXd gradient_covariance(dimensions, dimensions);
    for (Eigen::Index i = 0; i < dimensions; ++i) {
        for (Eigen::Index j = 0; j < dimensions; ++j) {
            gradient_covariance(i, j) =
                kernel.covarianceBlock(anchor, anchor, i, j)(0, 0);
        }
    }

    const gpr::ConstrainedChartCovariance constrained(chart);
    const Eigen::MatrixXd expected =
        constrained.isotropicAmbient(magnitude / (length * length));
    EXPECT_TRUE(gradient_covariance.isApprox(expected, 1.0e-11));
}

TEST(ConstrainedChartCovarianceTest, RejectsInvalidLatentGram)
{
    const auto chart = makeWaterChart(false);
    const gpr::ConstrainedChartCovariance constrained(chart);
    Eigen::MatrixXd bad(chart->rank(), chart->rank() + 1);
    bad.setOnes();
    EXPECT_THROW(
        static_cast<void>(constrained.projectLatent(bad)),
        std::invalid_argument);
    EXPECT_THROW((void)gpr::ConstrainedChartCovariance(nullptr),
                 std::invalid_argument);
}
