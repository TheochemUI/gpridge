// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>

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

TEST(Matern52Test, PreparedMeanMatchesCrossCovarianceProduct)
{
    const gpr::Matern52 kernel(identityChart(), 1.9, 0.85);
    Eigen::MatrixXd training(3, 2);
    training << 0.0, 0.0, 0.35, -0.25, -0.4, 0.5;
    Eigen::VectorXd weights(training.rows() * 3);
    for (Eigen::Index i = 0; i < weights.size(); ++i)
        weights(i) = std::sin(0.5 * static_cast<double>(i) + 0.2);

    Eigen::MatrixXd query(3, 2);
    query << 0.15, -0.1, 0.0, 0.0, -0.2, 0.3;
    const Eigen::VectorXd expected =
        kernel.jointEnergyGradientCrossCovariance(query, training) * weights;
    const Eigen::VectorXd prepared =
        kernel.prepareMean(training, weights)(query);
    const Eigen::VectorXd applied =
        kernel.applyJointCrossCovariance(query, training, weights);

    EXPECT_LT((prepared - expected).norm(), 1.0e-12 * (1.0 + expected.norm()));
    EXPECT_LT((applied - expected).norm(), 1.0e-12 * (1.0 + expected.norm()));
}

TEST(Matern52Test,
     AnalyticMeanHessianMatchesFiniteDifferenceAndIsSymmetricOnCharts)
{
    const gpr::Matern52 kernel(identityChart(), 1.9, 0.85);
    Eigen::MatrixXd training(3, 2);
    training << 0.0, 0.0, 0.35, -0.25, -0.4, 0.5;
    Eigen::VectorXd weights(training.rows() * 3);
    for (Eigen::Index i = 0; i < weights.size(); ++i)
        weights(i) = std::cos(0.4 * static_cast<double>(i) - 0.1);

    const auto mean = kernel.prepareMean(training, weights);
    const auto prep_vec = kernel.prepareMeanHessianVector(training, weights);
    const auto prep_hess = kernel.prepareMeanHessian(training, weights);

    Eigen::VectorXd position(2);
    position << 0.12, -0.18;
    Eigen::VectorXd direction(2);
    direction << 0.6, -0.8;

    Eigen::VectorXd direct_action, vec_action, hess_action;
    ASSERT_TRUE(kernel.meanHessianVector(training, weights, position, direction,
                                         direct_action));
    ASSERT_TRUE(prep_vec(position, direction, vec_action));
    const auto at_pos = prep_hess(position);
    ASSERT_TRUE(static_cast<bool>(at_pos));
    ASSERT_TRUE(at_pos(direction, hess_action));

    EXPECT_LT((direct_action - vec_action).norm(), 1.0e-14);
    EXPECT_LT((direct_action - hess_action).norm(), 1.0e-14);

    const double step = 1.0e-6;
    const auto grad_at = [&](const Eigen::VectorXd& x) {
        const Eigen::VectorXd pred = mean(x.transpose());
        return Eigen::Vector2d(pred(1), pred(2));
    };
    const Eigen::VectorXd fd = (grad_at(position + step * direction) -
                                grad_at(position - step * direction)) /
                               (2.0 * step);
    EXPECT_LT((direct_action - fd).norm(), 1.0e-7 * (1.0 + fd.norm()));

    // Symmetry check: u^T (H v) == v^T (H u).
    Eigen::VectorXd other_direction(2);
    other_direction << -0.35, 0.9;
    Eigen::VectorXd other_action;
    ASSERT_TRUE(at_pos(other_direction, other_action));
    EXPECT_NEAR(other_direction.dot(hess_action), direction.dot(other_action),
                1.0e-13 * (1.0 + hess_action.norm()));

    // Coincident query == training point remains finite and well-defined.
    const Eigen::VectorXd coincident = training.row(0).transpose();
    Eigen::VectorXd coincident_action;
    ASSERT_TRUE(kernel.meanHessianVector(training, weights, coincident,
                                         direction, coincident_action));
    EXPECT_TRUE(coincident_action.allFinite());
}

TEST(Matern52Test,
     NonlinearInternalChartMeanHessianMatchesFiniteDifferenceAndPullbackPrep)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    Eigen::VectorXd anchor(9);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;
    auto internals = std::make_shared<InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{
            PrimitiveInternal::bond(0, 1),
            PrimitiveInternal::bond(1, 2),
            PrimitiveInternal::angle(0, 1, 2),
        });
    const auto chart =
        std::make_shared<InternalCoordinateChart>(internals, anchor);

    Eigen::MatrixXd training(2, 9);
    training.row(0) = anchor.transpose();
    training.row(1) = anchor.transpose();
    training(1, 0) -= 0.04;
    training(1, 4) += 0.03;
    training(1, 8) -= 0.02;

    Eigen::VectorXd weights(training.rows() * 10);
    for (Eigen::Index i = 0; i < weights.size(); ++i)
        weights(i) = std::sin(0.35 * static_cast<double>(i) + 0.25);

    Eigen::VectorXd position = anchor;
    position(0) += 0.015;
    position(3) -= 0.02;
    position(7) += 0.025;
    Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.4, 0.5);

    for (const auto choice: {gpr::ChartScalarKernel::SquaredExponential,
                             gpr::ChartScalarKernel::Matern52}) {
        const auto kernel =
            gpr::makeChartScalarKernel(chart, 1.6, 0.75, choice);
        const auto mean = gpr::makeKernelMean(kernel, training, weights);
        const auto prep_hess = kernel->prepareMeanHessian(training, weights);
        ASSERT_TRUE(static_cast<bool>(prep_hess));
        const auto at_pos = prep_hess(position);
        ASSERT_TRUE(static_cast<bool>(at_pos));

        Eigen::VectorXd direct_action, prepared_action;
        ASSERT_TRUE(kernel->meanHessianVector(training, weights, position,
                                              direction, direct_action));
        ASSERT_TRUE(at_pos(direction, prepared_action));
        EXPECT_LT((direct_action - prepared_action).norm(),
                  1.0e-14 * (1.0 + direct_action.norm()));

        const double step = 1.0e-6;
        const auto grad_at = [&](const Eigen::VectorXd& x) {
            return Eigen::VectorXd(mean(x.transpose()).tail(9));
        };
        const Eigen::VectorXd fd = (grad_at(position + step * direction) -
                                    grad_at(position - step * direction)) /
                                   (2.0 * step);
        EXPECT_LT((direct_action - fd).norm(), 1.0e-6 * (1.0 + fd.norm()));
    }
}
