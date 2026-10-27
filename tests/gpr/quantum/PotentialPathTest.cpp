// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <Eigen/LU>
#include <cmath>
#include <stdexcept>

#include "gpr/quantum/PotentialPath.h"

namespace gpr::quantum {
namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

PathPotential quartic(bool coupled, bool analytic)
{
    PathPotential p;
    p.evaluate = [coupled](const V& x) {
        PotentialEvaluation out;
        out.gradient = V::Zero(x.size());
        const double a = x[0] * x[0] - 1.;
        out.energy = a * a;
        out.gradient[0] = 4 * x[0] * a;
        if (coupled) {
            const double b = x[1] - .25 * x[0];
            out.energy += 2 * b * b;
            out.gradient[0] -= b;
            out.gradient[1] = 4 * b;
        }
        return out;
    };
    if (analytic)
        p.hessian = [coupled](const V& x) {
            M h = M::Zero(x.size(), x.size());
            h(0, 0) = 12 * x[0] * x[0] - 4;
            if (coupled) {
                h(0, 0) += .25;
                h(0, 1) = h(1, 0) = -1;
                h(1, 1) = 4;
            }
            return h;
        };
    return p;
}

struct KinkProblem {
    MassMetric metric;
    std::vector<V> initial;
    PathConstraints constraints;
    AffinePathBoundary boundary;
    PotentialPathOptions options;
    KinkProblem(int d) : metric(V::Constant(d, 1.), V::Zero(d))
    {
        const int n = 24;
        options.duration = 8;
        options.hbar = .8;
        options.forceTolerance = 1e-8;
        options.maximumStep = .3;
        options.maximumIterations = 64;
        boundary.twist = -M::Identity(d, d);
        boundary.offset = V::Zero(d);
        double norm = 0;
        for (int j = 0; j < n; ++j) {
            const double t = (j - .5 * (n - 1)) * options.duration / n;
            const double x = std::tanh(std::sqrt(2.) * t), v = 1 - x * x;
            V point = V::Constant(d, x), direction = V::Constant(d, v);
            if (d == 2) {
                point[1] *= .25;
                direction[1] *= .25;
            }
            initial.push_back(point);
            constraints.normals.push_back(direction);
            norm += direction.squaredNorm();
        }
        constraints.target = V::Zero(1);
        for (std::size_t j = 0; j < initial.size(); ++j) {
            constraints.normals[j] /= std::sqrt(norm);
            constraints.target +=
                constraints.normals[j].transpose() * initial[j];
        }
    }
};
}  // namespace

TEST(PotentialPath, QuarticTwistedOrbitMeetsFullAndConstraintCriteria)
{
    KinkProblem problem(1);
    const auto out = optimizePotentialPath(
        problem.initial, problem.metric, quartic(false, true), problem.boundary,
        problem.constraints, problem.options);
    ASSERT_TRUE(out.converged) << out.failure;
    EXPECT_TRUE(out.fullStationarityQualified);
    EXPECT_TRUE(out.conditionalStationarityQualified);
    EXPECT_LE(out.fullForce, problem.options.forceTolerance);
    EXPECT_LE(out.constraintResidual, problem.options.constraintTolerance);
    ASSERT_EQ(out.path.size(), problem.initial.size());
    EXPECT_GT(std::abs(out.path.front()[0]), .8);
    EXPECT_GT(out.action, 0);
    EXPECT_NEAR(out.actionOverHbar, out.action / problem.options.hbar, 1e-13);
    EXPECT_GT(out.acceptedSteps, 0u);
    EXPECT_GT(out.hessianEvaluations, 0u);
    EXPECT_EQ(out.energies.size(), out.path.size());
}

TEST(PotentialPath, CoupledQuarticBathAndForceDifferenceHessiansAgree)
{
    KinkProblem problem(2);
    const auto exact = optimizePotentialPath(
        problem.initial, problem.metric, quartic(true, true), problem.boundary,
        problem.constraints, problem.options);
    const auto fd = optimizePotentialPath(
        problem.initial, problem.metric, quartic(true, false), problem.boundary,
        problem.constraints, problem.options);
    ASSERT_TRUE(exact.converged) << exact.failure;
    ASSERT_TRUE(fd.converged) << fd.failure;
    EXPECT_LE(exact.fullForce, 1e-8);
    EXPECT_LE(fd.fullForce, 1e-8);
    EXPECT_LE(exact.constraintResidual, 1e-10);
    EXPECT_LE(fd.constraintResidual, 1e-10);
    EXPECT_NEAR(exact.action, fd.action, 1e-10);
    for (std::size_t j = 0; j < exact.path.size(); ++j)
        EXPECT_LT((exact.path[j] - fd.path[j]).norm(), 1e-7);
    EXPECT_GT(fd.evaluations, exact.evaluations);
    EXPECT_GT(std::abs(exact.path.front()[0]), .8);
}

TEST(PotentialPath, MassMetricMapsPhysicalGradientHessianAndAffineBoundary)
{
    V mass(2), origin(2), x(2), g(2), translation(2);
    mass << 4, 1;
    origin << .7, -.4;
    x << 1.1, .3;
    g << 6, -2;
    translation << .2, -.1;
    MassMetric metric(mass, origin);
    const V q = metric.weighted(x);
    EXPECT_LT((metric.physical(q) - x).norm(), 1e-14);
    V expected(2);
    expected << 3, -2;
    EXPECT_LT((metric.gradient(g) - expected).norm(), 1e-14);
    M physical(2, 2), h(2, 2);
    physical << 8, 2, 2, 5;
    h << 2, 1, 1, 5;
    EXPECT_LT((metric.hessian(physical) - h).norm(), 1e-14);
    M linear(2, 2);
    linear << 0, -.5, 2, 0;
    const auto boundary = physicalPathBoundary(metric, linear, translation);
    EXPECT_LT((metric.physical(boundary.twist * q + boundary.offset) -
               (linear * x + translation))
                  .norm(),
              1e-14);
    EXPECT_LT((boundary.twist.transpose() * boundary.twist - M::Identity(2, 2))
                  .norm(),
              1e-14);
    EXPECT_THROW(
        physicalPathBoundary(metric, 2 * M::Identity(2, 2), translation),
        std::invalid_argument);
    EXPECT_THROW(MassMetric(V::Zero(2), origin), std::invalid_argument);
}

TEST(PotentialPath,
     NonunitMassSingleNodeUsesPhysicalCallbacksWithoutConstraints)
{
    MassMetric metric(V::Constant(1, 4), V::Constant(1, .7));
    AffinePathBoundary boundary{M::Identity(1, 1), V::Zero(1)};
    PotentialPathOptions options;
    options.duration = 3;
    options.forceTolerance = 1e-10;
    options.maximumStep = .5;
    const auto out =
        optimizePotentialPath({metric.weighted(V::Constant(1, 1.3))}, metric,
                              quartic(false, true), boundary, {}, options);
    ASSERT_TRUE(out.converged) << out.failure;
    EXPECT_LE(out.fullForce, 1e-10);
    EXPECT_NEAR(out.physicalPath[0][0], 1., 1e-10);
    EXPECT_LT(out.energies[0], 1e-18);
}

TEST(PotentialPath, ConditionalStationarityDoesNotClaimFullStationarity)
{
    MassMetric metric(V::Ones(2), V::Zero(2));
    PathPotential potential;
    potential.evaluate = [](const V& x) {
        return PotentialEvaluation{.5 * x.squaredNorm(), V(x)};
    };
    potential.hessian = [](const V&) { return M(M::Identity(2, 2)); };
    PathConstraints constraints;
    constraints.normals = {M::Zero(2, 1)};
    constraints.normals[0](0, 0) = 1;
    constraints.target = V::Ones(1);
    AffinePathBoundary boundary{M::Identity(2, 2), V::Zero(2)};
    PotentialPathOptions options;
    options.requireFullStationarity = false;
    options.maximumStep = 1;
    V initial(2);
    initial << 1, 2;
    const auto out = optimizePotentialPath({initial}, metric, potential,
                                           boundary, constraints, options);
    ASSERT_TRUE(out.converged) << out.failure;
    EXPECT_TRUE(out.conditionalStationarityQualified);
    EXPECT_FALSE(out.fullStationarityQualified);
    EXPECT_NEAR(out.fullForce, 1, 1e-12);
    EXPECT_LE(out.conditionalForce, options.forceTolerance);
    EXPECT_NEAR(out.normalForces[0], 1, 1e-12);
    options.requireFullStationarity = true;
    options.maximumIterations = 2;
    const auto full = optimizePotentialPath(out.path, metric, potential,
                                            boundary, constraints, options);
    EXPECT_FALSE(full.converged);
    EXPECT_FALSE(full.fullStationarityQualified);
    EXPECT_FALSE(full.failure.empty());
    EXPECT_EQ(full.path.size(), 1u);
    EXPECT_TRUE(full.path[0].allFinite());
}

TEST(PotentialPath, BoundedFailureRetainsPathAndMeasuredState)
{
    KinkProblem problem(1);
    problem.options.maximumIterations = 0;
    const auto out = optimizePotentialPath(
        problem.initial, problem.metric, quartic(false, true), problem.boundary,
        problem.constraints, problem.options);
    EXPECT_FALSE(out.converged);
    EXPECT_FALSE(out.failure.empty());
    EXPECT_EQ(out.iterations, 0u);
    EXPECT_EQ(out.path.size(), problem.initial.size());
    EXPECT_EQ(out.energies.size(), out.path.size());
    EXPECT_EQ(out.evaluations, out.path.size() + 1);
    ASSERT_EQ(out.history.size(), 1u);
    EXPECT_GT(out.fullForce, problem.options.forceTolerance);
    for (const auto& q: out.path)
        EXPECT_TRUE(q.allFinite());
}

TEST(PotentialPath,
     AffineBoundaryActionGradientAndNewtonMatchIndependentQuadratic)
{
    const int d = 2, n = 3, total = d * n;
    const double duration = 1.7, h = duration / n;
    V masses(d), origin(d), translation(d), linear(d);
    masses << 2, 5;
    origin << .4, -.7;
    translation << .1, -.2;
    linear << -.3, .2;
    const V roots = masses.array().sqrt().matrix();
    MassMetric metric(masses, origin);
    M rotation(d, d);
    rotation << std::cos(.6), -std::sin(.6), std::sin(.6), std::cos(.6);
    const M physicalLinear =
        roots.cwiseInverse().asDiagonal() * rotation * roots.asDiagonal();
    const auto boundary =
        physicalPathBoundary(metric, physicalLinear, translation);
    M curvature(d, d);
    curvature << 3, .7, .7, 1.5;
    PathPotential p;
    p.evaluate = [&](const V& x) {
        return PotentialEvaluation{.5 * x.dot(curvature * x) + linear.dot(x),
                                   V(curvature * x + linear)};
    };
    p.hessian = [&](const V&) { return M(curvature); };
    V flat(total);
    flat << .3, -.2, .5, .1, -.4, .6;
    std::vector<V> initial;
    for (int j = 0; j < n; ++j)
        initial.push_back(flat.segment(j * d, d));
    auto action = [&](const V& q) {
        double sum = 0;
        std::vector<V> physical;
        for (int j = 0; j < n; ++j)
            physical.push_back(origin +
                               q.segment(j * d, d).cwiseQuotient(roots));
        physical.push_back(physicalLinear * physical.front() + translation);
        for (int j = 0; j <= n; ++j) {
            const double weight = (j == 0 || j == n) ? .5 : 1.;
            sum += h * weight *
                   (.5 * physical[j].dot(curvature * physical[j]) +
                    linear.dot(physical[j]));
        }
        for (int j = 0; j < n; ++j) {
            const V left = q.segment(j * d, d);
            const V right =
                j + 1 < n ? V(q.segment((j + 1) * d, d))
                          : V((physical.back() - origin).cwiseProduct(roots));
            sum += (right - left).squaredNorm() / (2 * h);
        }
        return sum;
    };
    PotentialPathOptions options;
    options.duration = duration;
    options.maximumIterations = 0;
    const auto measured =
        optimizePotentialPath(initial, metric, p, boundary, {}, options);
    EXPECT_NEAR(measured.action, action(flat), 1e-13);
    for (int axis = 0; axis < total; ++axis) {
        V plus = flat, minus = flat;
        plus[axis] += 1e-5;
        minus[axis] -= 1e-5;
        EXPECT_NEAR(h * measured.fullGradient[axis / d][axis % d],
                    (action(plus) - action(minus)) / (2e-5), 2e-9);
    }
    M dense = M::Zero(total, total);
    V affine = V::Zero(total);
    for (int j = 0; j <= n; ++j) {
        M map = M::Zero(d, total);
        V base = origin;
        if (j < n)
            map.block(0, j * d, d, d) = roots.cwiseInverse().asDiagonal();
        else {
            map.leftCols(d) =
                physicalLinear * roots.cwiseInverse().asDiagonal();
            base = physicalLinear * origin + translation;
        }
        const double weight = (j == 0 || j == n) ? .5 : 1.;
        dense += h * weight * map.transpose() * curvature * map;
        affine += h * weight * map.transpose() * (curvature * base + linear);
    }
    for (int j = 0; j < n; ++j) {
        M link = M::Zero(d, total);
        link.block(0, j * d, d, d) -= M::Identity(d, d);
        V offset = V::Zero(d);
        if (j + 1 < n)
            link.block(0, (j + 1) * d, d, d) += M::Identity(d, d);
        else {
            link.leftCols(d) += rotation;
            offset = roots.cwiseProduct(physicalLinear * origin + translation -
                                        origin);
        }
        dense += link.transpose() * link / h;
        affine += link.transpose() * offset / h;
    }
    const V oracle = dense.fullPivLu().solve(-affine);
    options.maximumIterations = 1;
    options.maximumStep = 100;
    options.forceTolerance = 1e-10;
    const auto optimized =
        optimizePotentialPath(initial, metric, p, boundary, {}, options);
    ASSERT_TRUE(optimized.converged) << optimized.failure;
    EXPECT_EQ(optimized.acceptedSteps, 1u);
    for (int j = 0; j < n; ++j)
        EXPECT_LT((optimized.path[j] - oracle.segment(j * d, d)).norm(), 1e-11);
    EXPECT_LE(optimized.fullForce, 1e-10);
    EXPECT_EQ(optimized.hessianEvaluations, static_cast<std::size_t>(n + 1));
}
TEST(PotentialPath, SearchCurvatureCannotReplacePhysicalFluctuations)
{
    const MassMetric metric(V::Constant(1, 4), V::Constant(1, .7));
    const AffinePathBoundary boundary{M::Identity(1, 1), V::Zero(1)};
    for (bool split: {false, true}) {
        auto potential = quartic(false, true);
        std::size_t searches = 0, physicalHessians = 0;
        potential.searchHessian = [&](const V&) {
            ++searches;
            return M(M::Constant(1, 1, 7.5));
        };
        potential.hessian = [&](const V& x) {
            ++physicalHessians;
            return M(M::Constant(1, 1, 12 * x[0] * x[0] - 4));
        };
        PotentialPathOptions options;
        options.duration = .8;
        options.forceTolerance = 1e-10;
        options.maximumIterations = 80;
        if (split) options.harmonicReferenceHessian = M::Constant(1, 1, .1);
        const std::vector<V> initial{metric.weighted(V::Constant(1, 1.08))};
        const auto search = optimizePotentialPath(initial, metric, potential,
                                                  boundary, {}, options);
        ASSERT_TRUE(search.converged) << search.failure;
        EXPECT_LE(search.fullForce, options.forceTolerance);
        EXPECT_EQ(physicalHessians, 0u);
        EXPECT_EQ(search.hessianEvaluations, 0u);
        EXPECT_EQ(search.searchHessianEvaluations, searches);
        EXPECT_GT(searches, 0u);
        EXPECT_TRUE(search.fluctuationSegments.empty());
        options.retainQuadratic = true;
        searches = physicalHessians = 0;
        const auto retained = optimizePotentialPath(initial, metric, potential,
                                                    boundary, {}, options);
        ASSERT_TRUE(retained.converged) << retained.failure;
        EXPECT_EQ(physicalHessians, 2u);
        EXPECT_EQ(retained.hessianEvaluations, physicalHessians);
        EXPECT_EQ(retained.searchHessianEvaluations, searches);
        ASSERT_EQ(retained.fluctuationSegments.size(), 1u);
        auto exact = quartic(false, true);
        options.maximumIterations = 0;
        const auto checked = optimizePotentialPath(retained.path, metric, exact,
                                                   boundary, {}, options);
        ASSERT_TRUE(checked.converged) << checked.failure;
        ASSERT_EQ(checked.fluctuationSegments.size(), 1u);
        EXPECT_NEAR(retained.action, checked.action, 1e-14);
        EXPECT_LT((retained.fluctuationSegments[0].A -
                   checked.fluctuationSegments[0].A)
                      .norm(),
                  1e-14);
        EXPECT_LT((retained.fluctuationSegments[0].rightEndpoint() -
                   checked.fluctuationSegments[0].rightEndpoint())
                      .norm(),
                  1e-14);
        EXPECT_LT((retained.fluctuationSegments[0].L -
                   checked.fluctuationSegments[0].L)
                      .norm(),
                  1e-14);
        EXPECT_EQ(retained.fluctuationSegments[0].logDetL,
                  checked.fluctuationSegments[0].logDetL);
    }
}
TEST(PotentialPath, BatchCallbacksPreserveActualAffineEndpointAndNumerics)
{
    const MassMetric metric(V::Constant(1, 4), V::Constant(1, .7));
    const AffinePathBoundary boundary{-M::Identity(1, 1), V::Constant(1, .3)};
    const std::vector<V> initial{V::Constant(1, .2), V::Constant(1, .5),
                                 V::Constant(1, .8)};
    PathPotential scalar;
    scalar.evaluate = [](const V& x) {
        return PotentialEvaluation{1.5 * x.squaredNorm(), V(3 * x)};
    };
    scalar.hessian = [](const V&) { return M(M::Constant(1, 1, 3)); };
    for (bool split: {false, true}) {
        PotentialPathOptions options;
        options.duration = 2;
        options.maximumStep = 5;
        options.forceTolerance = 1e-11;
        options.retainQuadratic = true;
        if (split) options.harmonicReferenceHessian = M::Constant(1, 1, .2);
        const auto serial = optimizePotentialPath(initial, metric, scalar,
                                                  boundary, {}, options);
        ASSERT_TRUE(serial.converged) << serial.failure;
        auto batch = scalar;
        batch.evaluate = {};
        std::size_t batches = 0, requested = 0;
        batch.evaluateBatch = [&](const std::vector<V>& points) {
            ++batches;
            requested += points.size();
            if (points.size() == initial.size() + 1) {
                const V start = metric.weighted(points.front());
                EXPECT_LT(
                    (points.back() -
                     metric.physical(boundary.twist * start + boundary.offset))
                        .norm(),
                    1e-14);
            }
            std::vector<PotentialEvaluation> values;
            for (const auto& point: points)
                values.push_back(scalar.evaluate(point));
            return values;
        };
        const auto parallel = optimizePotentialPath(initial, metric, batch,
                                                    boundary, {}, options);
        ASSERT_TRUE(parallel.converged) << parallel.failure;
        EXPECT_EQ(parallel.batchEvaluations, batches);
        EXPECT_EQ(parallel.evaluations, requested);
        EXPECT_EQ(parallel.evaluations, serial.evaluations);
        EXPECT_EQ(parallel.hessianEvaluations, serial.hessianEvaluations);
        EXPECT_EQ(parallel.acceptedSteps, serial.acceptedSteps);
        EXPECT_EQ(parallel.fullForce, serial.fullForce);
        EXPECT_EQ(parallel.action, serial.action);
        EXPECT_EQ(parallel.endpointEnergy, serial.endpointEnergy);
        for (std::size_t j = 0; j < initial.size(); ++j)
            EXPECT_EQ(parallel.path[j][0], serial.path[j][0]);
        batch.hessian = {};
        const auto differences = optimizePotentialPath(initial, metric, batch,
                                                       boundary, {}, options);
        ASSERT_TRUE(differences.converged) << differences.failure;
        EXPECT_NEAR(differences.action, serial.action, 1e-12);
        EXPECT_GT(differences.evaluations, parallel.evaluations);
    }
}

TEST(PotentialPath, InvalidBatchRetainsFailureWithoutQualifyingAPath)
{
    PathPotential potential;
    potential.evaluateBatch = [](const std::vector<V>&) {
        return std::vector<PotentialEvaluation>{};
    };
    const auto result = optimizePotentialPath(
        {V::Zero(1)}, MassMetric(V::Ones(1), V::Zero(1)), potential,
        {M::Identity(1, 1), V::Zero(1)}, {}, {});
    EXPECT_FALSE(result.converged);
    EXPECT_FALSE(result.fullStationarityQualified);
    EXPECT_FALSE(result.conditionalStationarityQualified);
    EXPECT_EQ(result.batchEvaluations, 1u);
    EXPECT_NE(result.failure.find("wrong number"), std::string::npos);
}
TEST(PotentialPath, AmplitudeSlicesRecoverTheNonconstantPeriodicBranch)
{
    for (int count: {8, 24}) {
        const MassMetric metric(V::Ones(1), V::Zero(1));
        const AffinePathBoundary boundary{M::Identity(1, 1), V::Zero(1)};
        auto potential = quartic(false, true);
        potential.searchHessian = [](const V&) {
            return M(M::Constant(1, 1, -4));
        };
        PotentialPathOptions options;
        options.duration = 3.3;
        options.forceTolerance = 1e-10;
        options.maximumIterations = 80;
        options.maximumStep = .15;
        options.requireFullStationarity = false;
        options.harmonicReferenceHessian = M::Zero(1, 1);
        auto slice = [&](double amplitude) {
            std::vector<V> initial;
            PathConstraints constraints;
            constraints.target = V::Zero(2);
            for (int j = 0; j < count; ++j) {
                const double angle = 2 * std::acos(-1.) * j / count;
                initial.push_back(V::Constant(1, amplitude * std::cos(angle)));
                M normals(1, 2);
                normals << std::sin(angle) / std::sqrt(count / 2.),
                    std::cos(angle) / std::sqrt(count / 2.);
                constraints.normals.push_back(normals);
                constraints.target += normals.transpose() * initial.back();
            }
            return optimizePotentialPath(initial, metric, potential, boundary,
                                         constraints, options);
        };
        double lower = .15, upper = .55;
        const auto left = slice(lower), right = slice(upper);
        ASSERT_TRUE(left.converged) << left.failure;
        ASSERT_TRUE(right.converged) << right.failure;
        ASSERT_LT(left.normalForces[1], 0);
        ASSERT_GT(right.normalForces[1], 0);
        PotentialPathResult root;
        for (int iteration = 0; iteration < 36; ++iteration) {
            const double amplitude = .5 * (lower + upper);
            root = slice(amplitude);
            ASSERT_TRUE(root.converged) << root.failure;
            if (root.normalForces[1] < 0)
                lower = amplitude;
            else
                upper = amplitude;
        }
        EXPECT_LE(root.fullForce, 1e-8);
        EXPECT_LE(root.constraintResidual, options.constraintTolerance);
        EXPECT_GT(root.path.front()[0], .1);
        EXPECT_LT(root.path[count / 2][0], -.1);
        EXPECT_EQ(root.hessianEvaluations, 0u);
        EXPECT_GT(root.searchHessianEvaluations, 0u);
    }
}
}  // namespace gpr::quantum
