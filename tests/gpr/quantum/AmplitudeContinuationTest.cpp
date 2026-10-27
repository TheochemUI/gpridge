// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>

#include "gpr/quantum/AmplitudeContinuation.h"

namespace gpr::quantum {
namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
struct Problem {
    MassMetric metric;
    PathPotential potential;
    AffinePathBoundary boundary;
    PathConstraints constraints;
    AmplitudeContinuationOptions options;
    std::vector<V> initial;
    Problem(int d, int count)
        : metric(V::Ones(d), V::Zero(d)),
          boundary{M::Identity(d, d), V::Zero(d)}
    {
        potential.evaluate = [](const V& x) {
            const double a = x[0] * x[0] - 1;
            PotentialEvaluation result{a * a, V::Zero(x.size())};
            result.gradient[0] = 4 * x[0] * a;
            if (x.size() == 2) {
                const double z = x[1] - .25 * x[0];
                result.energy += 2 * z * z;
                result.gradient[0] -= z;
                result.gradient[1] = 4 * z;
            }
            return result;
        };
        M saddle = M::Constant(d, d, -4);
        if (d == 2) saddle << -3.75, -1, -1, 4;
        potential.searchHessian = [saddle](const V&) { return saddle; };
        const Eigen::SelfAdjointEigenSolver<M> modes(saddle);
        options.path.harmonicReferenceHessian =
            modes.eigenvectors() *
            modes.eigenvalues().cwiseMax(0.).asDiagonal() *
            modes.eigenvectors().transpose();
        options.path.duration = 3.3;
        options.path.forceTolerance = 1e-8;
        options.path.maximumIterations = 80;
        options.path.maximumStep = .15;
        options.maximumSamples = 12;
        constraints.target = V::Zero(2);
        V direction = V::Ones(d);
        if (d == 2) direction[1] = .25;
        const V unit = direction.normalized();
        for (int j = 0; j < count; ++j) {
            const double angle = 2 * std::acos(-1.) * j / count;
            initial.push_back(.15 * std::cos(angle) * direction);
            M normals(d, 2);
            normals.col(0) = std::sin(angle) * unit / std::sqrt(count / 2.);
            normals.col(1) = std::cos(angle) * unit / std::sqrt(count / 2.);
            constraints.normals.push_back(normals);
            constraints.target += normals.transpose() * initial.back();
        }
    }
};
}  // namespace
TEST(AmplitudeContinuation, RecoversNonzeroFullForceRootsWithCoupledBath)
{
    for (int d: {1, 2})
        for (int count: {8, 24}) {
            Problem problem(d, count);
            const auto result = continuePotentialPathAmplitude(
                problem.initial, problem.metric, problem.potential,
                problem.boundary, problem.constraints, problem.options);
            ASSERT_TRUE(result.converged)
                << "d=" << d << " N=" << count << " " << result.failure;
            EXPECT_TRUE(result.bracketed);
            ASSERT_GE(result.samples.size(), 2u);
            EXPECT_LE(result.samples.size(), problem.options.maximumSamples);
            EXPECT_LT(result.samples.front().forceOverCoordinate.value(), 0);
            EXPECT_GT(result.samples[1].forceOverCoordinate.value(), 0);
            EXPECT_TRUE(result.solution().fullStationarityQualified);
            EXPECT_LE(result.solution().fullForce,
                      problem.options.path.forceTolerance);
            EXPECT_GT(result.solution().path.front()[0], .1);
            EXPECT_LT(result.solution().path[count / 2][0], -.1);
            for (const auto& sample: result.samples) {
                EXPECT_GT(sample.coordinate, 0);
                EXPECT_TRUE(sample.path.conditionalStationarityQualified);
                EXPECT_EQ(sample.path.hessianEvaluations, 0u);
                EXPECT_GT(sample.path.searchHessianEvaluations, 0u);
                EXPECT_LE(sample.path.constraintResidual,
                          problem.options.path.constraintTolerance);
            }
        }
}
TEST(AmplitudeContinuation, ConditionalSamplesCannotQualifyAnUnresolvedRoot)
{
    Problem problem(1, 8);
    problem.options.maximumSamples = 2;
    const auto result = continuePotentialPathAmplitude(
        problem.initial, problem.metric, problem.potential, problem.boundary,
        problem.constraints, problem.options);
    ASSERT_EQ(result.samples.size(), 2u);
    EXPECT_TRUE(result.bracketed);
    EXPECT_FALSE(result.converged);
    EXPECT_FALSE(result.failure.empty());
    EXPECT_TRUE(result.samples[0].path.conditionalStationarityQualified);
    EXPECT_TRUE(result.samples[1].path.conditionalStationarityQualified);
    EXPECT_FALSE(result.samples[0].path.fullStationarityQualified);
    EXPECT_FALSE(result.samples[1].path.fullStationarityQualified);
}
TEST(AmplitudeContinuation, InvalidAmplitudeInputsDoNotEvaluateThePotential)
{
    Problem problem(1, 8);
    std::size_t calls = 0;
    problem.potential.evaluate = [&](const V&) {
        ++calls;
        return PotentialEvaluation{};
    };
    for (double factor: {0., -1., 5.}) {
        problem.options.lowerFactor = factor;
        EXPECT_THROW(
            continuePotentialPathAmplitude(
                problem.initial, problem.metric, problem.potential,
                problem.boundary, problem.constraints, problem.options),
            std::invalid_argument);
    }
    problem.options.lowerFactor = 1;
    problem.constraints.target[1] = 0;
    EXPECT_THROW(continuePotentialPathAmplitude(
                     problem.initial, problem.metric, problem.potential,
                     problem.boundary, problem.constraints, problem.options),
                 std::invalid_argument);
    EXPECT_EQ(calls, 0u);
}
}  // namespace gpr::quantum
