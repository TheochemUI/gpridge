// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "gpr/covariance_functions/ConditionedKernel.h"
#include "gpr/linalg/CholeskyPanels.h"
#ifdef GPR_LINALG_SCALAPACK
#include "gpr/linalg/DistributedState.h"
#endif

namespace {
class GaussianKernel final : public gpr::KernelOperator {
public:
    Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                    const Eigen::MatrixXd& right,
                                    Eigen::Index a,
                                    Eigen::Index b) const override
    {
        Eigen::MatrixXd result(left.rows(), right.rows());
        for (Eigen::Index i = 0; i < left.rows(); ++i) {
            for (Eigen::Index j = 0; j < right.rows(); ++j) {
                const Eigen::VectorXd delta = left.row(i) - right.row(j);
                double entry = std::exp(-0.5 * delta.squaredNorm());
                if (a >= 0 && b >= 0)
                    entry *= (a == b ? 1.0 : 0.0) - delta(a) * delta(b);
                else if (a >= 0)
                    entry *= -delta(a);
                else if (b >= 0)
                    entry *= delta(b);
                result(i, j) = entry;
            }
        }
        return result;
    }

    Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const override
    {
        if (positions.rows() > 3)
            throw std::length_error(
                "joint anchor-query assembly exceeds storage");
        return KernelOperator::jointEnergyGradientCovariance(positions);
    }
};
}  // namespace

TEST(CholeskyPanels, PreserveVectorAndMatrixSolvesAcrossPanelBoundaries)
{
    for (const Eigen::Index order: {1, 63, 64, 65, 193}) {
        SCOPED_TRACE(order);
        Eigen::MatrixXd lower = Eigen::MatrixXd::Zero(order, order);
        for (Eigen::Index column = 0; column < order; ++column) {
            lower(column, column) = 2.0 + 0.01 * column;
            for (Eigen::Index row = column + 1; row < order; ++row)
                lower(row, column) =
                    0.02 * std::sin(0.13 * row + 0.27 * column);
        }
        const Eigen::MatrixXd covariance = lower * lower.transpose();
        const auto factor = gpr::linalg::CholeskyPanels::fromLower(lower);
        EXPECT_LE(
            factor.storedElements(),
            order * (order + gpr::linalg::CholeskyPanels::panel_columns) / 2);
        Eigen::MatrixXd rhs(order, 5);
        for (Eigen::Index column = 0; column < rhs.cols(); ++column)
            for (Eigen::Index row = 0; row < order; ++row)
                rhs(row, column) = std::cos(0.07 * row - 0.31 * column);
        const Eigen::MatrixXd expected = covariance.llt().solve(rhs);
        Eigen::MatrixXd whitened = rhs;
        factor.forwardSolveInPlace(whitened);
        EXPECT_LT((lower * whitened - rhs).norm(), 1e-12);
        Eigen::MatrixXd actual = rhs;
        factor.solveInPlace(actual);
        EXPECT_LT((actual - expected).norm(), 1e-12);
        Eigen::VectorXd vector = rhs.col(2);
        factor.solveInPlace(vector);
        EXPECT_LT((vector - expected.col(2)).norm(), 1e-12);
    }
}

TEST(CholeskyPanels, EmptyRightHandSideDoesNotTouchANullCoefficient)
{
    Eigen::MatrixXd lower = Eigen::MatrixXd::Identity(4, 4);
    lower(1, 0) = 0.25;
    const auto factor = gpr::linalg::CholeskyPanels::fromLower(lower);
    Eigen::MatrixXd empty_columns(4, 0);
    factor.forwardSolveInPlace(empty_columns);
    factor.solveInPlace(empty_columns);
    EXPECT_EQ(empty_columns.rows(), 4);
    EXPECT_EQ(empty_columns.cols(), 0);

    const auto none = gpr::linalg::CholeskyPanels::fromLower(Eigen::MatrixXd());
    Eigen::MatrixXd empty_factor(0, 2);
    none.forwardSolveInPlace(empty_factor);
    none.solveInPlace(empty_factor);
    EXPECT_EQ(empty_factor.rows(), 0);
    EXPECT_EQ(empty_factor.cols(), 2);
}

TEST(ConditionedKernelProjection, CompactFactorsKeepPredictionLocal)
{
    class Kernel final : public gpr::KernelOperator {
    public:
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index a,
                                        Eigen::Index b) const override
        {
            return GaussianKernel{}.covarianceBlock(left, right, a, b);
        }
    };
    auto kernel = std::make_shared<Kernel>();
    gpr::Coord anchors(97, 2), query(2, 2);
    for (Eigen::Index row = 0; row < anchors.rows(); ++row)
        anchors.row(row) << 0.13 * row, std::sin(0.27 * row);
    query << -0.3, 0.5, 0.7, -0.1;
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(291, 0.05, 0.1);
    Eigen::MatrixXd aa = kernel->jointEnergyGradientCovariance(anchors);
    aa.diagonal() += noise;
    const Eigen::MatrixXd aq =
        kernel->jointEnergyGradientCrossCovariance(anchors, query);
    const Eigen::MatrixXd expected =
        kernel->jointEnergyGradientCovariance(query) -
        aq.transpose() * aa.llt().solve(aq);
    std::shared_ptr<gpr::linalg::DistributedState> execution;
    int ranks = 1, rank = 0;
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    execution = std::make_shared<gpr::linalg::DistributedState>(
        runtime.communication());
    execution->configure(17, 0);
    ranks = runtime.nprocs();
    rank = runtime.myrank();
#endif
    gpr::ConditionalKernelProjection projection;
    Eigen::MatrixXd covariance;
    ASSERT_TRUE(projection.prepare(*kernel, anchors, query, noise, covariance,
                                   execution));
    EXPECT_LT((covariance - expected).norm(), 1e-11);
    const auto conditioned = std::move(projection).intoKernel(kernel, anchors);
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(6, -0.5, 0.8);
    for (int owner = 0; owner < ranks; ++owner) {
        if (rank == owner) {
            EXPECT_LT(
                (conditioned->jointEnergyGradientCovariance(query) - expected)
                    .norm(),
                1e-11);
            const auto mean = conditioned->prepareMean(query, weights);
            EXPECT_LT((mean(query) - expected * weights).norm(), 1e-11);
        }
#ifdef GPR_LINALG_SCALAPACK
        MPI_Barrier(runtime.world_comm());
#endif
    }
}

TEST(ConditionedKernelProjection, SeparateBlocksMatchDenseConditioning)
{
    auto kernel = std::make_shared<GaussianKernel>();
    gpr::Coord anchors(3, 2), query(2, 2);
    anchors << -0.7, 0.2, 0.1, -0.4, 0.8, 0.6;
    query << -0.3, 0.5, 0.7, -0.1;
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(9, 1e-4, 9e-4);
    Eigen::MatrixXd aa = kernel->jointEnergyGradientCovariance(anchors);
    aa.diagonal() += noise;
    const Eigen::MatrixXd aq =
        kernel->jointEnergyGradientCrossCovariance(anchors, query);
    const Eigen::MatrixXd qq = kernel->jointEnergyGradientCovariance(query);
    const Eigen::MatrixXd expected = qq - aq.transpose() * aa.llt().solve(aq);

    std::shared_ptr<gpr::linalg::DistributedState> execution;
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    execution = std::make_shared<gpr::linalg::DistributedState>(
        runtime.communication());
    execution->configure(2, 0);
#endif
    gpr::ConditionalKernelProjection projection;
    Eigen::MatrixXd actual;
    ASSERT_TRUE(
        projection.prepare(*kernel, anchors, query, noise, actual, execution));
    EXPECT_LT((actual - expected).norm(), 1e-12);
    const auto conditioned = std::move(projection).intoKernel(kernel, anchors);
    EXPECT_LT(
        (conditioned->jointEnergyGradientCovariance(query) - expected).norm(),
        1e-12);

    const gpr::Coord unseen = query.array() + 0.03;
    const Eigen::MatrixXd ua =
        kernel->jointEnergyGradientCrossCovariance(unseen, anchors);
    const Eigen::MatrixXd expected_cross =
        kernel->jointEnergyGradientCrossCovariance(unseen, query) -
        ua * aa.llt().solve(aq);
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(6, -0.5, 0.8);
    EXPECT_LT((gpr::makeKernelMean(conditioned, query, weights)(unseen) -
               expected_cross * weights)
                  .norm(),
              1e-12);
}

#ifdef GPR_LINALG_SCALAPACK
TEST(ConditionedKernelProjection, PreparedTilesMatchDenseConditioning)
{
    class PreparedKernel final : public gpr::KernelOperator {
    public:
        mutable int preparations = 0, tiles = 0;
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index a,
                                        Eigen::Index b) const override
        {
            return GaussianKernel{}.covarianceBlock(left, right, a, b);
        }
        JointCovarianceTileFunction prepareJointCovarianceTiles(
            const Eigen::MatrixXd& rows) const override
        {
            ++preparations;
            return [this, rows](Eigen::Index i, Eigen::Index j) {
                ++tiles;
                return GaussianKernel{}.jointEnergyGradientCrossCovariance(
                    rows.middleRows(i, 1), rows.middleRows(j, 1));
            };
        }
        Eigen::MatrixXd jointEnergyGradientCrossCovariance(
            const Eigen::MatrixXd& left,
            const Eigen::MatrixXd& right) const override
        {
            if (left.rows() == 1 && right.rows() == 1)
                throw std::logic_error(
                    "anchor tiles must use prepared geometry");
            return KernelOperator::jointEnergyGradientCrossCovariance(left,
                                                                      right);
        }
    };
    PreparedKernel kernel;
    gpr::Coord anchors(7, 2), query(2, 2);
    for (Eigen::Index i = 0; i < anchors.rows(); ++i)
        anchors.row(i) << 0.13 * i, std::sin(0.27 * i);
    query << -0.3, 0.5, 0.7, -0.1;
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(21, 0.01, 0.03);
    Eigen::MatrixXd aa = kernel.jointEnergyGradientCovariance(anchors);
    aa.diagonal() += noise;
    const Eigen::MatrixXd aq =
        kernel.jointEnergyGradientCrossCovariance(anchors, query);
    const Eigen::MatrixXd expected =
        kernel.jointEnergyGradientCovariance(query) -
        aq.transpose() * aa.llt().solve(aq);
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    for (const int tile_size: {3, 5, 64}) {
        SCOPED_TRACE(tile_size);
        auto execution = std::make_shared<gpr::linalg::DistributedState>(
            runtime.communication());
        execution->configure(tile_size, 0);
        kernel.preparations = kernel.tiles = 0;
        gpr::ConditionalKernelProjection projection;
        Eigen::MatrixXd covariance;
        ASSERT_TRUE(projection.prepare(kernel, anchors, query, noise,
                                       covariance, execution));
        EXPECT_LT((covariance - expected).norm(), 1e-12);
        EXPECT_EQ(kernel.preparations, 1);
        int total_tiles = kernel.tiles;
        MPI_Allreduce(MPI_IN_PLACE, &total_tiles, 1, MPI_INT, MPI_SUM,
                      runtime.world_comm());
        EXPECT_GE(total_tiles, 28);
    }
}

TEST(ConditionedKernelProjection, DistributedInputFailuresAreCollective)
{
    GaussianKernel kernel;
    gpr::Coord anchors(2, 2), query(1, 2), positions(3, 2);
    anchors << -0.7, 0.2, 0.1, -0.4;
    query << -0.3, 0.5;
    positions << anchors, query;
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(6, 1e-3);
    const Eigen::MatrixXd joint =
        kernel.jointEnergyGradientCovariance(positions);
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    auto execution = std::make_shared<gpr::linalg::DistributedState>(
        runtime.communication());
    execution->configure(2, 0);
    Eigen::VectorXd invalid_noise = noise;
    if (runtime.myrank() == runtime.nprocs() - 1) invalid_noise(0) = -1.0;
    Eigen::MatrixXd fixed = Eigen::MatrixXd::Zero(joint.rows(), joint.cols());
    if (runtime.myrank() == runtime.nprocs() - 1)
        fixed.conservativeResize(joint.rows() - 1, joint.cols());

    gpr::ConditionalKernelProjection projection;
    Eigen::MatrixXd covariance;
    EXPECT_FALSE(projection.prepare(kernel, anchors, query, invalid_noise,
                                    covariance, execution));
    EXPECT_FALSE(projection.prepare(joint, 2, 1, 2, invalid_noise, covariance,
                                    execution));
    EXPECT_FALSE(projection.prepare(joint, fixed, 2, 1, 2, noise, covariance,
                                    execution));
    ASSERT_TRUE(projection.prepare(kernel, anchors, query, noise, covariance,
                                   execution));
    Eigen::MatrixXd aa = kernel.jointEnergyGradientCovariance(anchors);
    aa.diagonal() += noise;
    const Eigen::MatrixXd aq =
        kernel.jointEnergyGradientCrossCovariance(anchors, query);
    const Eigen::MatrixXd expected =
        kernel.jointEnergyGradientCovariance(query) -
        aq.transpose() * aa.llt().solve(aq);
    EXPECT_LT((covariance - expected).norm(), 1e-12);
}

TEST(ConditionedKernelProjection, DistributedAnchorsUseBoundedKernelBlocks)
{
    class BoundedKernel final : public gpr::KernelOperator {
    public:
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index a,
                                        Eigen::Index b) const override
        {
            return GaussianKernel{}.covarianceBlock(left, right, a, b);
        }

        Eigen::MatrixXd jointEnergyGradientCovariance(
            const Eigen::MatrixXd& positions) const override
        {
            if (positions.rows() > 2)
                throw std::length_error("dense anchor covariance requested");
            return KernelOperator::jointEnergyGradientCovariance(positions);
        }

        Eigen::MatrixXd jointEnergyGradientCrossCovariance(
            const Eigen::MatrixXd& left,
            const Eigen::MatrixXd& right) const override
        {
            if (left.rows() > 2 && right.rows() > 2)
                throw std::length_error(
                    "dense anchor cross covariance requested");
            return KernelOperator::jointEnergyGradientCrossCovariance(left,
                                                                      right);
        }
    };
    auto kernel = std::make_shared<BoundedKernel>();
    gpr::Coord anchors(9, 2), query(2, 2);
    for (Eigen::Index i = 0; i < anchors.rows(); ++i)
        anchors.row(i) << 0.21 * i, std::sin(0.41 * i);
    query << -0.3, 0.5, 0.7, -0.1;
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(27, 1e-3, 27e-3);
    GaussianKernel reference;
    Eigen::MatrixXd aa =
        reference.KernelOperator::jointEnergyGradientCovariance(anchors);
    aa.diagonal() += noise;
    const Eigen::MatrixXd aq =
        reference.jointEnergyGradientCrossCovariance(anchors, query);
    const Eigen::MatrixXd qq = reference.jointEnergyGradientCovariance(query);
    const Eigen::MatrixXd expected = qq - aq.transpose() * aa.llt().solve(aq);
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    for (const int block_size: {2, 3, 32}) {
        SCOPED_TRACE(block_size);
        auto execution = std::make_shared<gpr::linalg::DistributedState>(
            runtime.communication());
        execution->configure(block_size, 0);
        gpr::ConditionalKernelProjection projection;
        Eigen::MatrixXd actual;
        ASSERT_TRUE(projection.prepare(*kernel, anchors, query, noise, actual,
                                       execution));
        EXPECT_LT((actual - expected).norm(), 2e-12);
        const auto conditioned =
            std::move(projection).intoKernel(kernel, anchors);
        EXPECT_LT((conditioned->jointEnergyGradientCovariance(query) - expected)
                      .norm(),
                  2e-12);
        const Eigen::VectorXd weights =
            Eigen::VectorXd::LinSpaced(6, -0.5, 0.8);
        const auto mean = conditioned->prepareMean(query, weights);
        // The consumed prediction factor supports a query on one rank alone.
        if (runtime.is_root())
            EXPECT_LT((mean(query) - expected * weights).norm(), 2e-12);
    }
}
#endif

TEST(ConditionedKernelProjection, KernelTilesPreserveTheLikelihoodAdjoint)
{
    GaussianKernel kernel;
    gpr::Coord positions(5, 2);
    positions << -0.7, 0.2, 0.1, -0.4, 0.8, 0.6, -0.3, 0.5, 0.7, -0.1;
    const Eigen::MatrixXd joint =
        kernel.KernelOperator::jointEnergyGradientCovariance(positions);
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(9, 1e-3, 9e-3);
    const std::vector<Eigen::Index> anchor_indices{0, 1,  2,  5, 6,
                                                   7, 10, 11, 12};
    const std::vector<Eigen::Index> query_indices{3, 4, 8, 9, 13, 14};
    const auto dense = [&](double amplitude) -> Eigen::MatrixXd {
        Eigen::MatrixXd aa = amplitude * joint(anchor_indices, anchor_indices);
        aa.diagonal() += noise;
        const Eigen::MatrixXd aq =
            amplitude * joint(anchor_indices, query_indices);
        return amplitude * joint(query_indices, query_indices) -
               aq.transpose() * aa.llt().solve(aq);
    };
    Eigen::MatrixXd weight(6, 6);
    for (Eigen::Index i = 0; i < 6; ++i)
        for (Eigen::Index j = 0; j < 6; ++j)
            weight(i, j) = std::cos(0.4 * (i + j));
    std::shared_ptr<gpr::linalg::DistributedState> execution;
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    execution = std::make_shared<gpr::linalg::DistributedState>(
        runtime.communication());
    execution->configure(2, 0);
#endif
    gpr::ConditionalKernelProjection projection;
    Eigen::MatrixXd covariance;
    ASSERT_TRUE(projection.prepare(kernel, positions.topRows(3),
                                   positions.bottomRows(2), noise, covariance,
                                   execution));
    EXPECT_LT((covariance - dense(1.0)).norm(), 2e-12);
    const Eigen::MatrixXd adjoint = projection.adjoint(weight);
    const double analytic = (adjoint.array() * joint.array()).sum();
    constexpr double step = 1e-5;
    const double numeric =
        (weight.array() * (dense(1.0 + step) - dense(1.0 - step)).array())
            .sum() /
        (2.0 * step);
    EXPECT_NEAR(analytic, numeric, 2e-8);
    for (Eigen::Index first = 0; first < positions.rows(); ++first) {
        const Eigen::MatrixXd rows = projection.adjointRows(weight, first, 1);
        ASSERT_EQ(rows.rows(), 3);
        for (Eigen::Index channel = 0; channel < 3; ++channel)
            EXPECT_LT((rows.row(channel) -
                       adjoint.row(channel * positions.rows() + first))
                          .norm(),
                      1e-12);
    }
}

TEST(ConditionedKernelProjection, CovarianceSumAndAdjointMatchDenseTransport)
{
    GaussianKernel kernel;
    gpr::Coord positions(3, 2);
    positions << -0.7, 0.2, 0.1, -0.4, 0.8, 0.6;
    const Eigen::MatrixXd joint =
        kernel.jointEnergyGradientCovariance(positions);
    Eigen::MatrixXd fixed = 0.2 * joint;
    fixed.diagonal().array() += 0.03;
    const Eigen::MatrixXd sum = joint + fixed;
    const std::vector<Eigen::Index> anchors{0, 1, 3, 4, 6, 7};
    const std::vector<Eigen::Index> query{2, 5, 8};
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(6, 1e-3, 6e-3);
    Eigen::MatrixXd aa = sum(anchors, anchors);
    aa.diagonal() += noise;
    const Eigen::MatrixXd aq = sum(anchors, query);
    const Eigen::MatrixXd weights = aa.llt().solve(aq);
    const Eigen::MatrixXd expected =
        sum(query, query) - aq.transpose() * weights;

    std::shared_ptr<gpr::linalg::DistributedState> execution;
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    execution = std::make_shared<gpr::linalg::DistributedState>(
        runtime.communication());
    execution->configure(2, 0);
#endif
    gpr::ConditionalKernelProjection projection;
    Eigen::MatrixXd actual;
    ASSERT_TRUE(
        projection.prepare(joint, fixed, 2, 1, 2, noise, actual, execution));
    EXPECT_LT((actual - expected).norm(), 1e-12);

    Eigen::MatrixXd transport = Eigen::MatrixXd::Zero(9, 3);
    transport(anchors, Eigen::placeholders::all) = -weights;
    transport(query, Eigen::placeholders::all).setIdentity();
    Eigen::Matrix3d weight;
    weight << 0.7, -0.2, 0.3, -0.2, -0.4, 0.1, 0.3, 0.1, 0.6;
    const Eigen::MatrixXd expected_adjoint =
        transport * weight * transport.transpose();
    const Eigen::MatrixXd adjoint = projection.adjoint(weight);
    EXPECT_LT((adjoint - expected_adjoint).norm(), 1e-12);
    EXPECT_EQ((adjoint - adjoint.transpose()).norm(), 0.0);
    EXPECT_NEAR((weight.array() * projection.derivative(joint).array()).sum(),
                (adjoint.array() * joint.array()).sum(), 1e-12);

    const Eigen::MatrixXd wrong = Eigen::MatrixXd::Zero(8, 8);
    EXPECT_FALSE(
        projection.prepare(joint, wrong, 2, 1, 2, noise, actual, execution));
    EXPECT_THROW(projection.adjoint(weight), std::invalid_argument);
}

TEST(ConditionedKernelProjection, BoundedAdjointRowsMatchDenseTransport)
{
    GaussianKernel kernel;
    gpr::Coord positions(3, 2);
    positions << -0.7, 0.2, 0.1, -0.4, 0.8, 0.6;
    const Eigen::MatrixXd joint =
        kernel.jointEnergyGradientCovariance(positions);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(6, 0.04);
    const std::vector<Eigen::Index> anchors{0, 1, 3, 4, 6, 7};
    const std::vector<Eigen::Index> query{2, 5, 8};
    Eigen::MatrixXd aa = joint(anchors, anchors);
    aa.diagonal() += noise;
    Eigen::MatrixXd transport = Eigen::MatrixXd::Zero(9, 3);
    transport(anchors, Eigen::placeholders::all) =
        -aa.llt().solve(joint(anchors, query));
    transport(query, Eigen::placeholders::all).setIdentity();
    Eigen::Matrix3d weight;
    weight << 0.7, -0.2, 0.3, 0.4, -0.4, 0.1, 0.3, -0.5, 0.6;
    const Eigen::MatrixXd expected = transport *
                                     (0.5 * (weight + weight.transpose())) *
                                     transport.transpose();
    std::shared_ptr<gpr::linalg::DistributedState> execution;
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    execution = std::make_shared<gpr::linalg::DistributedState>(
        runtime.communication());
    execution->configure(2, 0);
#endif
    gpr::ConditionalKernelProjection projection;
    Eigen::MatrixXd covariance;
    ASSERT_TRUE(
        projection.prepare(joint, 2, 1, 2, noise, covariance, execution));
    for (Eigen::Index first = 0; first <= 3; ++first) {
        for (Eigen::Index count = 0; count <= 3 - first; ++count) {
            const auto rows = projection.adjointRows(weight, first, count);
            ASSERT_EQ(rows.rows(), count * 3);
            ASSERT_EQ(rows.cols(), 9);
            for (Eigen::Index channel = 0; channel < 3; ++channel)
                EXPECT_LT((rows.middleRows(channel * count, count) -
                           expected.middleRows(channel * 3 + first, count))
                              .norm(),
                          1e-12);
        }
    }
    EXPECT_THROW(projection.adjointRows(weight, -1, 1), std::invalid_argument);
    EXPECT_THROW(projection.adjointRows(weight, 2, 2), std::invalid_argument);
    EXPECT_THROW(projection.adjointRows(weight, 0, -1), std::invalid_argument);
    EXPECT_THROW(projection.adjointRows(Eigen::MatrixXd::Zero(2, 2), 0, 1),
                 std::invalid_argument);
}

TEST(ConditionedKernelProjection, ObservationLiftMatchesIndependentTransport)
{
    GaussianKernel kernel;
    gpr::Coord positions(3, 2);
    positions << -0.7, 0.2, 0.1, -0.4, 0.8, 0.6;
    const Eigen::MatrixXd joint =
        kernel.jointEnergyGradientCovariance(positions);
    const std::vector<Eigen::Index> anchors{0, 1, 3, 4, 6, 7};
    const std::vector<Eigen::Index> query{2, 5, 8};
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(6, 0.02, 0.05);
    Eigen::MatrixXd aa = joint(anchors, anchors);
    aa.diagonal() += noise;
    Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(9, 3);
    expected(anchors, Eigen::placeholders::all) =
        -aa.llt().solve(joint(anchors, query));
    expected(query, Eigen::placeholders::all).setIdentity();
    std::shared_ptr<gpr::linalg::DistributedState> execution;
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    execution = std::make_shared<gpr::linalg::DistributedState>(
        runtime.communication());
    execution->configure(2, 0);
#endif
    gpr::ConditionalKernelProjection projection;
    Eigen::MatrixXd covariance;
    ASSERT_TRUE(
        projection.prepare(joint, 2, 1, 2, noise, covariance, execution));
    for (Eigen::Index first = 0; first <= 3; ++first)
        for (Eigen::Index count = 0; count <= 3 - first; ++count) {
            const auto actual = projection.observationLiftRows(first, count);
            ASSERT_EQ(actual.rows(), 3 * count);
            ASSERT_EQ(actual.cols(), 3);
            for (Eigen::Index channel = 0; channel < 3; ++channel)
                EXPECT_LT((actual.middleRows(channel * count, count) -
                           expected.middleRows(channel * 3 + first, count))
                              .norm(),
                          1e-12);
        }
    EXPECT_EQ(projection.observationLiftRows(2, 1),
              Eigen::Matrix3d::Identity());
    EXPECT_THROW(static_cast<void>(projection.observationLiftRows(-1, 1)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(projection.observationLiftRows(2, 2)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(projection.observationLiftRows(0, -1)),
                 std::invalid_argument);
    gpr::ConditionalKernelProjection invalid;
    EXPECT_THROW(static_cast<void>(invalid.observationLiftRows(0, 0)),
                 std::invalid_argument);
}

TEST(ConditionedKernelProjection,
     FactoredChartGradientMatchesConditionalDifferences)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    gpr::Coord positions(5, 2);
    positions << -0.7, 0.2, 0.1, -0.4, 0.8, 0.6, -0.3, 0.7, 0.6, -0.2;
    Eigen::Matrix<double, 1, 2> constraint;
    constraint << 1.0, 1.0;
    auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        Eigen::Vector2d::Zero(), constraint);
    Kernel kernel(chart, 1.3, 0.8);
    const Eigen::MatrixXd joint =
        kernel.jointEnergyGradientCovariance(positions);
    Eigen::MatrixXd fixed = 0.2 * joint;
    fixed.diagonal().array() += 0.03;
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(9, 0.02, 0.05);
    const std::vector<Eigen::Index> anchors{0, 1, 2, 5, 6, 7, 10, 11, 12};
    const std::vector<Eigen::Index> query{3, 4, 8, 9, 13, 14};
    Eigen::MatrixXd weight(6, 6);
    for (Eigen::Index j = 0; j < weight.cols(); ++j)
        for (Eigen::Index i = 0; i < weight.rows(); ++i)
            weight(i, j) = std::sin(0.17 * (i + j)) - 0.2 * (i == j);
    auto context = gpr::linalg::MpiContext::local();
    std::shared_ptr<gpr::linalg::DistributedState> execution;
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
    execution = std::make_shared<gpr::linalg::DistributedState>(
        runtime.communication());
    execution->configure(2, 0);
#endif
    gpr::ConditionalKernelProjection projection;
    Eigen::MatrixXd covariance;
    ASSERT_TRUE(projection.prepare(joint, fixed, 3, 2, 2, noise, covariance,
                                   execution));
    const auto result = kernel.contractJointLogHyperparameterDerivatives(
        positions,
        [&](Eigen::Index first, Eigen::Index count) -> Eigen::MatrixXd {
            return projection.observationLiftRows(first, count) * weight;
        },
        [&](Eigen::Index first, Eigen::Index count) {
            return projection.observationLiftRows(first, count);
        },
        context, gpr::linalg::LocalExecutor(1));
    const auto conditioned = [&](const Kernel& candidate) -> Eigen::MatrixXd {
        const Eigen::MatrixXd full =
            candidate.jointEnergyGradientCovariance(positions) + fixed;
        Eigen::MatrixXd aa = full(anchors, anchors);
        aa.diagonal() += noise;
        const Eigen::MatrixXd aq = full(anchors, query);
        return full(query, query) - aq.transpose() * aa.llt().solve(aq);
    };
    constexpr double h = 1e-5;
    for (Eigen::Index parameter = 0; parameter < 2; ++parameter) {
        Kernel derivative(chart, 1.3, 0.8), plus(chart, 1.3, 0.8),
            minus(chart, 1.3, 0.8);
        derivative.setDerivative(parameter == 0
                                     ? Kernel::Derivative::LogMagnitudeVariance
                                     : Kernel::Derivative::LogLengthScale);
        const Eigen::MatrixXd differential = projection.derivative(
            derivative.jointEnergyGradientCovariance(positions));
        const double analytic = (weight.array() * differential.array()).sum();
        EXPECT_NEAR(result(parameter), analytic,
                    5e-12 * (1.0 + std::abs(analytic)));
        if (parameter == 0) {
            plus.setMagnitudeVariance(1.3 * std::exp(h));
            minus.setMagnitudeVariance(1.3 * std::exp(-h));
        } else {
            plus.setLengthScale(0.8 * std::exp(h));
            minus.setLengthScale(0.8 * std::exp(-h));
        }
        const Eigen::MatrixXd difference =
            (conditioned(plus) - conditioned(minus)) / (2 * h);
        const double finite_difference =
            (weight.array() * difference.array()).sum();
        EXPECT_NEAR(result(parameter), finite_difference,
                    2e-7 * (1.0 + std::abs(finite_difference)));
    }
}
