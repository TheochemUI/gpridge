// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "gpr/quantum/CentralHessianColumns.h"
namespace gpr::quantum {
namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
PotentialEvaluation quartic(const V& x)
{
    const M a = (M(2, 2) << 2, .3, .3, 4).finished();
    const V u = (V(2) << .7, -.4).finished();
    const double t = u.dot(x);
    return {.5 * x.dot(a * x) + .15 * std::pow(t, 4),
            V(a * x + .6 * std::pow(t, 3) * u)};
}
}  // namespace
TEST(CentralHessianColumns, RetainsOrderedCoupledColumnsAtEveryCenter)
{
    const std::vector<V> centers = {(V(2) << .2, -.3).finished(),
                                    (V(2) << -.7, .9).finished()};
    PathPotential potential;
    std::size_t batches = 0, retained = 0;
    potential.evaluateBatch = [&](const std::vector<V>& points) {
        EXPECT_EQ(points.size(), centers.size());
        ++batches;
        std::vector<PotentialEvaluation> result;
        for (const auto& point: points)
            result.push_back(quartic(point));
        return result;
    };
    const double step = .03125;
    evaluateCentralHessianColumns(
        centers, {1, 0}, step, potential, [&](const auto& batch) {
            EXPECT_EQ(batches, 2 * (retained + 1));
            EXPECT_EQ(batch.column, retained == 0 ? 1 : 0);
            const M a = (M(2, 2) << 2, .3, .3, 4).finished();
            const V u = (V(2) << .7, -.4).finished();
            ASSERT_EQ(batch.columns.size(), centers.size());
            for (std::size_t j = 0; j < centers.size(); ++j) {
                const double t = u.dot(centers[j]), ui = u[batch.column];
                const V expected =
                    a.col(batch.column) +
                    .6 * (3 * t * t * ui + step * step * ui * ui * ui) * u;
                EXPECT_LT((batch.columns[j] - expected).norm(), 2e-13);
                EXPECT_DOUBLE_EQ(batch.separations[j], 2 * step);
                EXPECT_DOUBLE_EQ(batch.positivePositions[j][batch.column],
                                 centers[j][batch.column] + step);
                EXPECT_DOUBLE_EQ(batch.negativePositions[j][batch.column],
                                 centers[j][batch.column] - step);
            }
            ++retained;
        });
    EXPECT_EQ(retained, 2);
    EXPECT_EQ(batches, 4);
}
TEST(CentralHessianColumns, UsesRepresentableSeparationAndPointFallback)
{
    PathPotential potential;
    std::size_t calls = 0, retained = 0;
    potential.evaluate = [&](const V& x) {
        ++calls;
        return PotentialEvaluation{0, V(2 * x)};
    };
    evaluateCentralHessianColumns(
        {V::Constant(1, 1e12)}, {0}, .001, potential, [&](const auto& batch) {
            ++retained;
            EXPECT_DOUBLE_EQ(batch.separations[0], .001953125);
            EXPECT_DOUBLE_EQ(batch.columns[0][0], 2);
        });
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(retained, 1);
    EXPECT_THROW(evaluateCentralHessianColumns(
                     {V::Constant(1, 1e20)}, {0}, 1e-6, potential,
                     [&](const auto&) { ++retained; }),
                 std::invalid_argument);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(retained, 1);
}
TEST(CentralHessianColumns, RejectsMalformedEvidenceWithoutRetention)
{
    const std::vector<V> centers = {V::Zero(2), V::Ones(2)};
    std::size_t retained = 0;
    auto retain = [&](const auto&) { ++retained; };
    PathPotential potential;
    potential.evaluateBatch = [](const auto&) {
        return std::vector<PotentialEvaluation>{};
    };
    EXPECT_THROW(
        evaluateCentralHessianColumns(centers, {0}, .01, potential, retain),
        std::runtime_error);
    potential.evaluateBatch = [](const auto& points) {
        return std::vector<PotentialEvaluation>(points.size(), {0, V::Zero(1)});
    };
    EXPECT_THROW(
        evaluateCentralHessianColumns(centers, {0}, .01, potential, retain),
        std::runtime_error);
    potential.evaluateBatch = [](const auto& points) {
        return std::vector<PotentialEvaluation>(
            points.size(),
            {0, V::Constant(2, std::numeric_limits<double>::quiet_NaN())});
    };
    EXPECT_THROW(
        evaluateCentralHessianColumns(centers, {0}, .01, potential, retain),
        std::runtime_error);
    EXPECT_EQ(retained, 0);
    EXPECT_THROW(
        evaluateCentralHessianColumns(centers, {0, 0}, .01, potential, retain),
        std::invalid_argument);
    EXPECT_THROW(
        evaluateCentralHessianColumns(centers, {2}, .01, potential, retain),
        std::invalid_argument);
}
TEST(CentralHessianColumns, RetentionFailureStopsFurtherNativeBatches)
{
    PathPotential potential;
    std::size_t batches = 0;
    potential.evaluateBatch = [&](const auto& points) {
        ++batches;
        std::vector<PotentialEvaluation> result;
        for (const auto& point: points)
            result.push_back(quartic(point));
        return result;
    };
    EXPECT_THROW(evaluateCentralHessianColumns(
                     {V::Zero(2)}, {0, 1}, .01, potential,
                     [](const auto&) {
                         throw std::runtime_error("Retention unavailable");
                     }),
                 std::runtime_error);
    EXPECT_EQ(batches, 2);
}
}  // namespace gpr::quantum
