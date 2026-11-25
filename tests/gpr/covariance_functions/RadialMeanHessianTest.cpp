// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <memory>
#include <random>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/ConditionedKernel.h"
#include "../../../gpr/covariance_functions/KernelOperator.h"
#include "../../../gpr/covariance_functions/Matern52.h"
#include "../../../gpr/covariance_functions/RadialMeanHessian.h"
#include "radial_mean_hessian_reference.h"
#include "radial_mean_reference.h"

namespace {

namespace ref = radial_mean_hessian_reference;
using gpr::radial::Profile;

std::shared_ptr<const gpr::geometry::AffineCoordinateChart> affineChart(
    const Eigen::VectorXd& anchor, const Eigen::MatrixXd& constraints)
{
    return std::make_shared<gpr::geometry::AffineCoordinateChart>(anchor,
                                                                  constraints);
}

std::shared_ptr<const gpr::KernelOperator> makeKernel(
    Profile profile,
    std::shared_ptr<const gpr::geometry::CoordinateChart> chart,
    double variance, double length)
{
    if (profile == Profile::SquaredExponential)
        return std::make_shared<gpr::Pullback>(std::move(chart), variance,
                                               length);
    return std::make_shared<gpr::Matern52>(std::move(chart), variance, length);
}

struct Expansion {
    Eigen::MatrixXd training;
    Eigen::VectorXd weights;
};

Expansion referenceExpansion()
{
    Expansion e;
    e.training = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
        ref::kTraining.data());
    e.weights.resize(12);
    e.weights.head(3) =
        Eigen::Map<const Eigen::Vector3d>(ref::kEnergyWeights.data());
    const Eigen::Matrix3d gradient =
        Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
            ref::kGradientWeights.data());
    for (Eigen::Index d = 0; d < 3; ++d)
        e.weights.segment(3 * (d + 1), 3) = gradient.col(d);
    return e;
}

Expansion randomExpansion(Eigen::Index n, Eigen::Index dof, unsigned seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    Expansion e;
    e.training =
        Eigen::MatrixXd::NullaryExpr(n, dof, [&] { return uniform(rng); });
    e.weights = Eigen::VectorXd::NullaryExpr(n * (dof + 1),
                                             [&] { return uniform(rng); });
    return e;
}

Eigen::Matrix3d referenceMatrix(const std::array<double, 9>& values)
{
    return Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
        values.data());
}

Eigen::MatrixXd autodiffHessian(
    Profile profile, double variance, double length,
    const gpr::geometry::AffineCoordinateChart& chart, const Expansion& e,
    const Eigen::VectorXd& x)
{
    return radial_mean_reference::autodiffHessian(
        profile == Profile::SquaredExponential
            ? radial_mean_reference::Shape::SquaredExponential
            : radial_mean_reference::Shape::Matern52,
        variance, length, chart.tangentBasis(), chart.anchor(), e.training,
        e.weights, x);
}

double relativeError(const Eigen::MatrixXd& actual,
                     const Eigen::MatrixXd& expected)
{
    return (actual - expected).norm() / expected.norm();
}

class RadialMeanHessianTest : public ::testing::TestWithParam<Profile> { };

}  // namespace

TEST_P(RadialMeanHessianTest, MatchesSymPyReferenceAwayFromAndAtACentre)
{
    const Profile profile = GetParam();
    const auto chart =
        affineChart(Eigen::VectorXd::Zero(3), Eigen::MatrixXd(0, 3));
    const auto kernel =
        makeKernel(profile, chart, ref::kVariance, ref::kLength);
    const Expansion e = referenceExpansion();
    const auto dense = kernel->prepareMeanHessianMatrix(e.training, e.weights);
    const auto prepare = kernel->prepareMeanHessian(e.training, e.weights);
    ASSERT_TRUE(dense);
    ASSERT_TRUE(prepare);
    const bool se = profile == Profile::SquaredExponential;
    const Eigen::Vector3d query =
        Eigen::Map<const Eigen::Vector3d>(ref::kQuery.data());
    const Eigen::Vector3d direction =
        Eigen::Map<const Eigen::Vector3d>(ref::kDirection.data());
    const std::pair<Eigen::Vector3d, Eigen::Matrix3d> cases[] = {
        {query, referenceMatrix(se ? ref::k_se_query_hessian
                                   : ref::k_m52_query_hessian)},
        {e.training.row(0).transpose(),
         referenceMatrix(se ? ref::k_se_centre_hessian
                            : ref::k_m52_centre_hessian)}};
    for (const auto& [position, expected]: cases) {
        Eigen::MatrixXd hessian;
        ASSERT_TRUE(dense(position, hessian));
        EXPECT_LT(relativeError(hessian, expected), 1e-14);
        const auto action = prepare(position);
        ASSERT_TRUE(action);
        Eigen::VectorXd product;
        ASSERT_TRUE(action(direction, product));
        EXPECT_LT((product - expected * direction).norm(),
                  1e-14 * (expected * direction).norm());
    }
}

TEST_P(RadialMeanHessianTest, MatchesNestedAutoDiffOnAConstrainedChart)
{
    const Profile profile = GetParam();
    constexpr Eigen::Index dof = 6;
    Eigen::MatrixXd constraints(1, dof);
    constraints << 1.0, 1.0, 0.0, -1.0, 0.0, 0.5;
    const Eigen::VectorXd anchor = Eigen::VectorXd::LinSpaced(dof, -0.2, 0.3);
    const auto chart = affineChart(anchor, constraints);
    constexpr double variance = 1.3, length = 0.9;
    const auto kernel = makeKernel(profile, chart, variance, length);
    const Expansion e = randomExpansion(7, dof, 11);
    const auto dense = kernel->prepareMeanHessianMatrix(e.training, e.weights);
    const auto fitted = kernel->prepareMeanHessianVector(e.training, e.weights);
    ASSERT_TRUE(dense);
    ASSERT_TRUE(fitted);
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(dof, 0.35, -0.25);
    const Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(dof, -0.7, 0.4);
    const Eigen::MatrixXd expected =
        autodiffHessian(profile, variance, length, *chart, e, x);
    Eigen::MatrixXd hessian;
    ASSERT_TRUE(dense(x, hessian));
    EXPECT_LT(relativeError(hessian, expected), 1e-13);
    EXPECT_LT((hessian - hessian.transpose()).norm(), 1e-15 * hessian.norm());
    Eigen::VectorXd product;
    ASSERT_TRUE(fitted(x, v, product));
    EXPECT_LT((product - expected * v).norm(), 1e-13 * (expected * v).norm());
    EXPECT_LT((product - hessian * v).norm(), 1e-14 * product.norm());
    const Eigen::VectorXd jet = radial_mean_reference::autodiffHessianVector(
        profile == Profile::SquaredExponential
            ? radial_mean_reference::Shape::SquaredExponential
            : radial_mean_reference::Shape::Matern52,
        variance, length, chart->tangentBasis(), chart->anchor(), e.training,
        e.weights, x, v);
    EXPECT_LT((jet - expected * v).norm(), 1e-14 * (expected * v).norm());
    // The chart's normal is a null direction of the pullback.
    const Eigen::VectorXd normal = constraints.row(0).transpose().normalized();
    EXPECT_LT((hessian * normal).norm(), 1e-14 * hessian.norm());
}

TEST_P(RadialMeanHessianTest, ActionMatchesGradientDifferenceAsACheck)
{
    const Profile profile = GetParam();
    constexpr Eigen::Index dof = 4;
    const auto chart =
        affineChart(Eigen::VectorXd::Zero(dof), Eigen::MatrixXd(0, dof));
    const auto kernel = makeKernel(profile, chart, 0.8, 1.2);
    const Expansion e = randomExpansion(5, dof, 3);
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(dof, 0.1, -0.3);
    const Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(dof, 0.5, -0.2);
    const auto fitted = kernel->prepareMeanHessianVector(e.training, e.weights);
    ASSERT_TRUE(fitted);
    Eigen::VectorXd product;
    ASSERT_TRUE(fitted(x, v, product));
    const auto gradient = [&](const Eigen::VectorXd& at) {
        const Eigen::MatrixXd row = at.transpose();
        return Eigen::VectorXd(
            kernel->applyJointCrossCovariance(row, e.training, e.weights)
                .tail(dof));
    };
    constexpr double h = 1e-4;
    const Eigen::VectorXd difference =
        (8.0 * (gradient(x + h * v) - gradient(x - h * v)) -
         (gradient(x + 2 * h * v) - gradient(x - 2 * h * v))) /
        (12.0 * h);
    EXPECT_LT((product - difference).norm(), 1e-9 * product.norm());
}

INSTANTIATE_TEST_SUITE_P(Profiles, RadialMeanHessianTest,
                         ::testing::Values(Profile::SquaredExponential,
                                           Profile::Matern52),
                         [](const auto& info) {
                             return info.param == Profile::SquaredExponential
                                        ? std::string("SquaredExponential")
                                        : std::string("Matern52");
                         });

TEST(RadialMeanHessian, PreparedPullbackMatchesTheUnpreparedJet)
{
    constexpr Eigen::Index dof = 5;
    Eigen::MatrixXd constraints(1, dof);
    constraints << 0.0, 1.0, -1.0, 0.0, 0.0;
    const auto chart = affineChart(Eigen::VectorXd::Zero(dof), constraints);
    const gpr::Pullback pullback(chart, 1.1, 0.7);
    const Expansion e = randomExpansion(6, dof, 5);
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(dof, -0.1, 0.2);
    const Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(dof, 0.3, -0.6);
    Eigen::VectorXd unprepared, prepared;
    ASSERT_TRUE(
        pullback.meanHessianVector(e.training, e.weights, x, v, unprepared));
    const auto fitted =
        pullback.prepareMeanHessianVector(e.training, e.weights);
    ASSERT_TRUE(fitted);
    ASSERT_TRUE(fitted(x, v, prepared));
    EXPECT_LT((prepared - unprepared).norm(), 1e-14 * unprepared.norm());
}

TEST(RadialMeanHessian, SumDenseHessianIsTheSumOfItsTerms)
{
    constexpr Eigen::Index dof = 4;
    const auto chart =
        affineChart(Eigen::VectorXd::Zero(dof), Eigen::MatrixXd(0, dof));
    const auto se = makeKernel(Profile::SquaredExponential, chart, 1.0, 0.8);
    const auto m52 = makeKernel(Profile::Matern52, chart, 0.6, 1.4);
    const auto sum = std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const gpr::KernelOperator>>{se, m52});
    const Expansion e = randomExpansion(5, dof, 9);
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(dof, 0.2, -0.1);
    Eigen::MatrixXd total, first, second;
    ASSERT_TRUE(
        gpr::makeKernelMeanHessianMatrix(sum, e.training, e.weights)(x, total));
    ASSERT_TRUE(
        gpr::makeKernelMeanHessianMatrix(se, e.training, e.weights)(x, first));
    ASSERT_TRUE(gpr::makeKernelMeanHessianMatrix(m52, e.training, e.weights)(
        x, second));
    EXPECT_LT((total - first - second).norm(), 1e-15 * total.norm());
}

TEST(RadialMeanHessian, MaternOnACurvedChartRefusesInsteadOfDifferencing)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    Eigen::VectorXd anchor(9);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;
    auto internals = std::make_shared<InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                       PrimitiveInternal::bond(1, 2),
                                       PrimitiveInternal::angle(0, 1, 2)});
    const auto kernel = std::make_shared<gpr::Matern52>(
        std::make_shared<InternalCoordinateChart>(internals, anchor), 1.0, 1.0);
    Expansion e;
    e.training = anchor.transpose();
    e.weights = Eigen::VectorXd::LinSpaced(10, -0.5, 0.5);
    EXPECT_FALSE(kernel->prepareMeanHessian(e.training, e.weights));
    EXPECT_FALSE(kernel->prepareMeanHessianMatrix(e.training, e.weights));
    Eigen::VectorXd action;
    Eigen::VectorXd query = anchor;
    query(4) += 0.05;
    EXPECT_FALSE(kernel->meanHessianVector(
        e.training, e.weights, query, Eigen::VectorXd::Unit(9, 0), action));
    Eigen::MatrixXd hessian;
    EXPECT_FALSE(gpr::makeKernelMeanHessianMatrix(kernel, e.training,
                                                  e.weights)(query, hessian));
}

TEST(RadialMeanHessian, SumIsExactOnlyWhenEverySummandPreparesOne)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    const Eigen::Index dof = 9;
    Eigen::VectorXd anchor(dof);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;
    const auto affine = affineChart(anchor, Eigen::MatrixXd(0, dof));
    const auto se = makeKernel(Profile::SquaredExponential, affine, 1.0, 0.8);
    const auto m52 = makeKernel(Profile::Matern52, affine, 0.6, 1.4);
    const auto exact = std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const gpr::KernelOperator>>{se, m52});
    const Expansion e = randomExpansion(4, dof, 11);
    const auto exact_prepare = exact->prepareMeanHessian(e.training, e.weights);
    ASSERT_TRUE(exact_prepare);
    const Eigen::VectorXd query = anchor + 0.02 * Eigen::VectorXd::Ones(dof);
    const Eigen::VectorXd direction = Eigen::VectorXd::Unit(dof, 3);
    const auto sum_action = exact_prepare(query);
    const auto se_action = se->prepareMeanHessian(e.training, e.weights)(query);
    const auto m52_action =
        m52->prepareMeanHessian(e.training, e.weights)(query);
    ASSERT_TRUE(sum_action);
    ASSERT_TRUE(se_action);
    ASSERT_TRUE(m52_action);
    Eigen::VectorXd total, first, second;
    ASSERT_TRUE(sum_action(direction, total));
    ASSERT_TRUE(se_action(direction, first));
    ASSERT_TRUE(m52_action(direction, second));
    EXPECT_LT((total - first - second).norm(), 1e-12 * total.norm());

    auto internals = std::make_shared<InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                       PrimitiveInternal::bond(1, 2),
                                       PrimitiveInternal::angle(0, 1, 2)});
    const auto curved = std::make_shared<gpr::Matern52>(
        std::make_shared<InternalCoordinateChart>(internals, anchor), 1.0, 1.0);
    Expansion curved_rows;
    curved_rows.training = anchor.transpose();
    curved_rows.weights = Eigen::VectorXd::LinSpaced(dof + 1, -0.5, 0.5);
    ASSERT_FALSE(
        curved->prepareMeanHessian(curved_rows.training, curved_rows.weights));
    const auto mixed = std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const gpr::KernelOperator>>{
            makeKernel(Profile::SquaredExponential, affine, 1.0, 0.8), curved});
    EXPECT_FALSE(
        mixed->prepareMeanHessian(curved_rows.training, curved_rows.weights));
    EXPECT_FALSE(mixed->prepareMeanHessianMatrix(curved_rows.training,
                                                 curved_rows.weights));
    EXPECT_TRUE(exact->prepareMeanHessianMatrix(e.training, e.weights));
    EXPECT_TRUE(gpr::makeKernelMeanHessian(mixed, curved_rows.training,
                                           curved_rows.weights));
}

TEST(RadialMeanHessian, MixedSumAndNestedCompositesPropagateRefusalInBothOrders)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    const Eigen::Index dof = 9;
    Eigen::VectorXd anchor(dof);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;
    const auto affine = affineChart(anchor, Eigen::MatrixXd(0, dof));
    const auto exact_se =
        makeKernel(Profile::SquaredExponential, affine, 1.0, 0.8);
    const auto exact_m52 = makeKernel(Profile::Matern52, affine, 0.6, 1.4);
    auto internals = std::make_shared<InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1),
                                       PrimitiveInternal::bond(1, 2),
                                       PrimitiveInternal::angle(0, 1, 2)});
    const auto curved_m52 = std::make_shared<gpr::Matern52>(
        std::make_shared<InternalCoordinateChart>(internals, anchor), 1.0, 1.0);

    Expansion e;
    e.training = anchor.transpose();
    e.weights = Eigen::VectorXd::LinSpaced(dof + 1, -0.5, 0.5);
    const Eigen::VectorXd query = anchor + 0.02 * Eigen::VectorXd::Ones(dof);
    const Eigen::VectorXd direction = Eigen::VectorXd::Unit(dof, 3);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(dof + 1, 1e-3);

    const auto sum2 = [](std::shared_ptr<const gpr::KernelOperator> first,
                         std::shared_ptr<const gpr::KernelOperator> second)
        -> std::shared_ptr<const gpr::KernelOperator> {
        return std::make_shared<gpr::Sum>(
            std::vector<std::shared_ptr<const gpr::KernelOperator>>{
                std::move(first), std::move(second)});
    };
    const auto condition = [&](std::shared_ptr<const gpr::KernelOperator> child)
        -> std::shared_ptr<const gpr::KernelOperator> {
        return std::make_shared<gpr::ConditionedKernel>(std::move(child),
                                                        e.training, noise);
    };

    const std::vector<std::shared_ptr<const gpr::KernelOperator>> composites{
        sum2(curved_m52, exact_se),
        sum2(exact_se, curved_m52),
        sum2(curved_m52, exact_m52),
        sum2(exact_m52, curved_m52),
        sum2(sum2(curved_m52, exact_se), exact_m52),
        sum2(exact_m52, sum2(exact_se, curved_m52)),
        condition(sum2(curved_m52, exact_se)),
        condition(sum2(exact_se, curved_m52)),
        sum2(condition(sum2(curved_m52, exact_se)), exact_m52),
        sum2(exact_m52, condition(sum2(exact_se, curved_m52))),
    };

    for (std::size_t idx = 0; idx < composites.size(); ++idx) {
        SCOPED_TRACE(idx);
        const auto& kernel = composites[idx];
        EXPECT_FALSE(kernel->prepareMeanHessian(e.training, e.weights));
        EXPECT_FALSE(kernel->prepareMeanHessianMatrix(e.training, e.weights));
        bool all_exact = true;
        bool has_exact_or_refusal = false;
        const auto refusal_prepare = gpr::makeRefusalAwareKernelMeanHessian(
            kernel, e.training, e.weights, &all_exact, &has_exact_or_refusal);
        EXPECT_FALSE(all_exact);
        EXPECT_TRUE(has_exact_or_refusal);
        bool query_refused = false;
        const auto refusal_action = refusal_prepare(query, query_refused);
        ASSERT_TRUE(refusal_action);
        Eigen::VectorXd action;
        bool direction_refused = false;
        EXPECT_FALSE(refusal_action(direction, action, direction_refused));
        EXPECT_TRUE(direction_refused);
        EXPECT_FALSE(kernel->meanHessianVector(e.training, e.weights, query,
                                               direction, action));
        EXPECT_FALSE(gpr::makeKernelMeanHessianVector(
            kernel, e.training, e.weights)(query, direction, action));
        const auto prepared =
            gpr::makeKernelMeanHessian(kernel, e.training, e.weights)(query);
        ASSERT_TRUE(prepared);
        EXPECT_FALSE(prepared(direction, action));
        Eigen::MatrixXd dense;
        EXPECT_FALSE(gpr::makeKernelMeanHessianMatrix(kernel, e.training,
                                                      e.weights)(query, dense));
    }
}
