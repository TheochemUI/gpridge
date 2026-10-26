// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

#include "gpr/quantum/AmplitudeContinuation.h"
#include "gpr/quantum/SaddleFamilyRate.h"

namespace gpr::quantum {
namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
struct Problem {
    MassMetric metric{V::Ones(1), V::Zero(1)};
    PathPotential potential;
    AffinePathBoundary boundary{M::Identity(1, 1), V::Zero(1)};
    PathConstraints constraints;
    AmplitudeContinuationOptions options;
    std::vector<V> initial;
    explicit Problem(double phase)
    {
        potential.evaluate = [](const V& x) {
            const double residual = x[0] * x[0] - 1;
            return PotentialEvaluation{residual * residual,
                                       V::Constant(1, 4 * x[0] * residual)};
        };
        potential.hessian = [](const V& x) {
            return M::Constant(1, 1, 12 * x[0] * x[0] - 4);
        };
        potential.searchHessian = [](const V&) {
            return M::Constant(1, 1, -4);
        };
        options.path.duration = 3.3;
        options.path.hbar = .3;
        options.path.forceTolerance = 1e-9;
        options.path.maximumIterations = 40;
        options.path.maximumStep = .2;
        options.path.retainQuadratic = true;
        constraints.target = (V(2) << 0, .2).finished();
        for (int j = 0; j < 4; ++j) {
            const double angle = 2 * std::numbers::pi * j / 4 - phase;
            M normal(1, 2);
            normal << std::sin(angle) / std::sqrt(2.),
                std::cos(angle) / std::sqrt(2.);
            constraints.normals.push_back(normal);
            initial.push_back(V::Constant(1, .2 * normal(0, 1)));
        }
    }
    AmplitudeContinuationResult solve() const
    {
        return continuePotentialPathAmplitudeInPhasePlane(
            initial, metric, potential, boundary, constraints, 0, options);
    }
};
}  // namespace

TEST(PhasePlaneAmplitude, AConditionalPhaseMemberNeverClaimsFullStationarity)
{
    Problem p(.19);
    const auto result = p.solve();
    ASSERT_TRUE(result.phasePlaneStationarityQualified) << result.failure;
    EXPECT_FALSE(result.converged);
    EXPECT_TRUE(result.failure.empty());
    EXPECT_FALSE(result.solution().fullStationarityQualified);
    EXPECT_TRUE(result.solution().conditionalStationarityQualified);
    EXPECT_GT(result.solution().fullForce, 1e-3);
    ASSERT_TRUE(result.samples[result.selected].phasePlaneForce.has_value());
    EXPECT_LT(*result.samples[result.selected].phasePlaneForce, 1e-9);
    double quartic = 0;
    for (const auto& normal: p.constraints.normals)
        quartic += std::pow(normal(0, 1), 4);
    const double h = p.options.path.duration / 4;
    const double linear =
        4 * std::pow(std::sin(std::numbers::pi / 4), 2) / (h * h) - 4;
    EXPECT_NEAR(result.samples[result.selected].coordinate,
                std::sqrt(-linear / (4 * quartic)), 1e-10);
    const auto strict = continuePotentialPathAmplitude(
        p.initial, p.metric, p.potential, p.boundary, p.constraints, p.options);
    EXPECT_FALSE(strict.converged);
    EXPECT_FALSE(strict.phasePlaneStationarityQualified);
    const double epsilon = 1e-5;
    const auto left = Problem(.19 - epsilon).solve(),
               right = Problem(.19 + epsilon).solve();
    ASSERT_TRUE(left.phasePlaneStationarityQualified) << left.failure;
    ASSERT_TRUE(right.phasePlaneStationarityQualified) << right.failure;
    const double derivative =
        (right.solution().action - left.solution().action) / (2 * epsilon);
    EXPECT_NEAR(derivative,
                h * result.samples[result.selected].coordinate *
                    result.solution().normalForces[0],
                2e-8);
}

TEST(PhasePlaneAmplitude, NativePotentialFamilyRatesRespectCyclicCoverage)
{
    Problem p(0);
    auto referenceOptions = p.options.path;
    referenceOptions.maximumIterations = 0;
    const auto reactant =
        optimizePotentialPath(std::vector<V>(4, V::Ones(1)), p.metric,
                              p.potential, p.boundary, {}, referenceOptions);
    ASSERT_TRUE(reactant.fullStationarityQualified) << reactant.failure;
    const auto ref = gaussian::traceDeterminant(reactant.fluctuationSegments,
                                                M::Identity(1, 1));
    auto sample = [](double angle, double weight) {
        Problem model(angle);
        const auto result = model.solve();
        if (!result.phasePlaneStationarityQualified)
            throw std::runtime_error(result.failure);
        V normal(4), derivative(4), point(4);
        for (int j = 0; j < 4; ++j) {
            normal[j] = model.constraints.normals[j](0, 0);
            derivative[j] = -model.constraints.normals[j](0, 1);
            point[j] = result.solution().path[j][0];
        }
        return SaddleFamilyPoint{
            result.solution().action, weight,
            phasePlaneJacobian(normal, derivative, 0, point),
            gaussian::restrictedTraceDeterminant(
                result.solution().fluctuationSegments, M::Identity(1, 1),
                normal)};
    };
    std::vector<SaddleFamilyPoint> full, cell;
    for (int j = 0; j < 16; ++j)
        full.push_back(sample((j + .5) * 2 * std::numbers::pi / 16,
                              2 * std::numbers::pi / 16));
    for (int j = 0; j < 4; ++j)
        cell.push_back(
            sample((j + .5) * std::numbers::pi / 8, std::numbers::pi / 8));
    const double a =
        logImFSaddleFamilyRate(reactant.action, ref, full, p.options.path.hbar);
    const double b = logImFSaddleFamilyRate(reactant.action, ref, cell,
                                            p.options.path.hbar, 4);
    EXPECT_TRUE(std::isfinite(a));
    EXPECT_NEAR(a, b, 2e-9);
}

TEST(PhasePlaneAmplitude, InvalidPhaseColumnsDoNotEvaluateThePotential)
{
    Problem p(.19);
    std::size_t calls = 0;
    p.potential.evaluate = [&](const V&) {
        ++calls;
        return PotentialEvaluation{};
    };
    for (Eigen::Index phase: {-1, 1, 2})
        EXPECT_THROW(continuePotentialPathAmplitudeInPhasePlane(
                         p.initial, p.metric, p.potential, p.boundary,
                         p.constraints, phase, p.options),
                     std::invalid_argument);
    EXPECT_EQ(calls, 0u);
}
}  // namespace gpr::quantum
