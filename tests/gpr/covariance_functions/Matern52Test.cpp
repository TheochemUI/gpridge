// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/ManifoldEnergyForceKernel.h"
#include "../../../gpr/covariance_functions/Matern52.h"

namespace {

std::shared_ptr<const gpr::geometry::AffineCoordinateChart> identityChart()
{
    Eigen::VectorXd anchor = Eigen::VectorXd::Zero(2);
    const Eigen::MatrixXd constraints(0, 2);
    return std::make_shared<gpr::geometry::AffineCoordinateChart>(anchor,
                                                                  constraints);
}

std::shared_ptr<const gpr::geometry::InternalCoordinateChart> waterChart()
{
    Eigen::VectorXd anchor(9);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;
    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1),
            gpr::geometry::PrimitiveInternal::bond(1, 2),
            gpr::geometry::PrimitiveInternal::angle(0, 1, 2)});
    return std::make_shared<gpr::geometry::InternalCoordinateChart>(internals,
                                                                    anchor);
}

double closedForm(double radius, double signal_variance, double length)
{
    const double scaled = std::sqrt(5.0) * radius / length;
    return signal_variance *
           (1.0 + scaled + 5.0 * radius * radius / (3.0 * length * length)) *
           std::exp(-scaled);
}

}  // namespace

TEST(Matern52Test, ClosedFormMatchesSignalVarianceAndRadialValue)
{
    constexpr double signal_variance = 1.7;
    constexpr double length = 0.8;
    constexpr double radius = 0.5;
    const auto chart = identityChart();
    const gpr::Matern52 kernel(chart, signal_variance, length);

    Eigen::MatrixXd origin(1, 2);
    origin.setZero();
    EXPECT_DOUBLE_EQ(kernel.covarianceBlock(origin, origin, -1, -1)(0, 0),
                     signal_variance);
    EXPECT_DOUBLE_EQ(kernel.energyDiagonal(origin)(0), signal_variance);

    Eigen::MatrixXd shifted(1, 2);
    shifted << 0.3, 0.4;
    EXPECT_NEAR(kernel.covarianceBlock(origin, shifted, -1, -1)(0, 0),
                closedForm(radius, signal_variance, length), 1.0e-12);
    EXPECT_NEAR(closedForm(0.0, signal_variance, length), signal_variance, 0.0);
}

TEST(Matern52Test, ExplicitOptionDefaultsToSquaredExponential)
{
    constexpr double signal_variance = 1.7;
    constexpr double length = 0.8;
    const auto chart = identityChart();
    Eigen::MatrixXd origin(1, 2);
    origin.setZero();
    Eigen::MatrixXd shifted(1, 2);
    shifted << 0.3, 0.4;

    EXPECT_EQ(gpr::kDefaultChartScalarKernel,
              gpr::ChartScalarKernel::SquaredExponential);
    const auto selected =
        gpr::makeChartScalarKernel(chart, signal_variance, length);
    const gpr::ManifoldEnergyForceKernel squared(chart, signal_variance,
                                                 length);
    const gpr::Matern52 matern(chart, signal_variance, length);
    EXPECT_TRUE(selected->covarianceBlock(origin, shifted, -1, -1)
                    .isApprox(squared.covarianceBlock(origin, shifted, -1, -1),
                              1.0e-13));
    EXPECT_FALSE(
        selected->covarianceBlock(origin, shifted, -1, -1)
            .isApprox(matern.covarianceBlock(origin, shifted, -1, -1), 1.0e-8));

    const auto opted = gpr::makeChartScalarKernel(
        chart, signal_variance, length, gpr::ChartScalarKernel::Matern52);
    EXPECT_NEAR(opted->covarianceBlock(origin, shifted, -1, -1)(0, 0),
                closedForm(0.5, signal_variance, length), 1.0e-12);
}

TEST(Matern52Test, GradientChannelMatchesFiniteDifference)
{
    const gpr::Matern52 kernel(identityChart(), 2.0, 1.1);
    Eigen::MatrixXd left(1, 2);
    Eigen::MatrixXd right(1, 2);
    left << 0.2, -0.1;
    right << -0.4, 0.3;
    const double step = 1.0e-6;
    Eigen::MatrixXd right_plus = right;
    right_plus(0, 1) += step;
    Eigen::MatrixXd right_minus = right;
    right_minus(0, 1) -= step;
    const double finite =
        (kernel.covarianceBlock(left, right_plus, -1, -1)(0, 0) -
         kernel.covarianceBlock(left, right_minus, -1, -1)(0, 0)) /
        (2.0 * step);
    EXPECT_NEAR(kernel.covarianceBlock(left, right, -1, 1)(0, 0), finite,
                1.0e-8);
}

TEST(Matern52Test, MeanHessianMatchesFiniteDifferenceIncludingZeroSeparation)
{
    const gpr::Matern52 kernel(identityChart(), 1.9, 0.85);
    Eigen::MatrixXd training(3, 2);
    training << 0.1, -0.2, -0.5, 0.4, 0.7, 0.6;
    Eigen::VectorXd weights(9);
    weights << 0.8, -0.5, 0.3, 0.4, -0.2, 0.6, -0.3, 0.5, -0.4;

    const auto mean_fn = kernel.prepareMean(training, weights);
    const auto mean_eval = [&](const Eigen::VectorXd& pos) -> Eigen::VectorXd {
        Eigen::MatrixXd q(1, 2);
        q.row(0) = pos.transpose();
        return mean_fn ? mean_fn(q)
                       : kernel.applyJointCrossCovariance(q, training, weights);
    };

    const auto prepare_block =
        kernel.prepareMeanHessianBlock(training, weights);
    const auto prepare_matrix =
        kernel.prepareMeanHessianMatrix(training, weights);
    ASSERT_TRUE(static_cast<bool>(prepare_block));
    ASSERT_TRUE(static_cast<bool>(prepare_matrix));

    // Check both off-sample and exact zero-separation (at a training point).
    for (const Eigen::Vector2d& query:
         {Eigen::Vector2d(0.25, -0.05), Eigen::Vector2d(0.1, -0.2)}) {
        Eigen::MatrixXd H_analytic;
        ASSERT_EQ(prepare_matrix(query, H_analytic),
                  gpr::KernelOperator::MeanHessianStatus::Computed);
        ASSERT_EQ(H_analytic.rows(), 2);
        ASSERT_EQ(H_analytic.cols(), 2);
        EXPECT_NEAR((H_analytic - H_analytic.transpose()).norm(), 0.0, 1.0e-13);

        // 4th-order central FD of posterior gradient.
        constexpr double h = 1.0e-4;
        Eigen::MatrixXd H_fd(2, 2);
        for (int j = 0; j < 2; ++j) {
            const Eigen::Vector2d ej = Eigen::Vector2d::Unit(j);
            const Eigen::VectorXd gp1 = mean_eval(query + h * ej).tail(2);
            const Eigen::VectorXd gm1 = mean_eval(query - h * ej).tail(2);
            const Eigen::VectorXd gp2 = mean_eval(query + 2.0 * h * ej).tail(2);
            const Eigen::VectorXd gm2 = mean_eval(query - 2.0 * h * ej).tail(2);
            H_fd.col(j) = (8.0 * (gp1 - gm1) - (gp2 - gm2)) / (12.0 * h);
        }
        EXPECT_NEAR((H_analytic - H_fd).norm(), 0.0, 1.0e-8);

        // Block and vector actions agree with assembled matrix.
        Eigen::MatrixXd dirs(2, 3);
        dirs << 0.7, -0.3, 1.0, -0.5, 0.9, 0.0;
        const auto block_action = prepare_block(query);
        ASSERT_TRUE(static_cast<bool>(block_action));
        Eigen::MatrixXd HQ;
        ASSERT_TRUE(block_action(dirs, HQ));
        EXPECT_NEAR((HQ - H_analytic * dirs).norm(), 0.0, 1.0e-12);

        Eigen::VectorXd hv;
        ASSERT_TRUE(kernel.meanHessianVector(training, weights, query,
                                             dirs.col(0), hv));
        EXPECT_NEAR((hv - H_analytic * dirs.col(0)).norm(), 0.0, 1.0e-12);
    }
}

TEST(Matern52Test, NonAffineActionsUseTheSymmetricAssembledHessian)
{
    const auto chart = waterChart();
    ASSERT_TRUE(chart->valid());
    const gpr::Matern52 kernel(chart, 1.9, 0.85);
    const Eigen::VectorXd anchor = chart->anchor();

    Eigen::MatrixXd training(3, anchor.size());
    training.row(0) = anchor.transpose();
    training.row(1) = anchor.transpose();
    training.row(2) = anchor.transpose();
    training(1, 0) += 0.04;
    training(1, 4) -= 0.03;
    training(2, 3) -= 0.05;
    training(2, 7) += 0.02;
    Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(
        training.rows() * (training.cols() + 1), -0.4, 0.7);

    const auto prepare_block =
        kernel.prepareMeanHessianBlock(training, weights);
    const auto prepare_matrix =
        kernel.prepareMeanHessianMatrix(training, weights);
    ASSERT_TRUE(static_cast<bool>(prepare_block));
    ASSERT_TRUE(static_cast<bool>(prepare_matrix));

    Eigen::VectorXd query = anchor;
    query(0) += 0.02;
    query(4) -= 0.01;
    Eigen::MatrixXd hessian;
    ASSERT_EQ(prepare_matrix(query, hessian),
              gpr::KernelOperator::MeanHessianStatus::Computed);

    Eigen::MatrixXd directions(training.cols(), 2);
    directions.col(0) = Eigen::VectorXd::LinSpaced(training.cols(), -0.3, 0.5);
    directions.col(1) = Eigen::VectorXd::LinSpaced(training.cols(), 0.6, -0.2);
    Eigen::MatrixXd actions;
    const auto block = prepare_block(query);
    ASSERT_TRUE(static_cast<bool>(block));
    ASSERT_TRUE(block(directions, actions));
    EXPECT_NEAR((actions - hessian * directions).norm(), 0.0, 1.0e-11);
}
