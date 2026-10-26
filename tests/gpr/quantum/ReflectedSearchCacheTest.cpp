// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/ReflectedPotentialPath.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

namespace {
void check(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
PathConstraints emptyGauge(std::size_t nodes, Eigen::Index dimension)
{
    PathConstraints gauge;
    gauge.target = V::Zero(0);
    gauge.normals.assign(nodes, M(dimension, 0));
    return gauge;
}
}  // namespace

int main()
{
    try {
        std::size_t nativeValues = 0, searchValues = 0;
        PathPotential potential;
        potential.evaluate = [&](const V& x) {
            ++nativeValues;
            return PotentialEvaluation{.5 * x.squaredNorm(), x};
        };
        potential.searchHessian = [&](const V& x) {
            ++searchValues;
            return M(2 * M::Identity(x.size(), x.size()));
        };
        constexpr std::size_t nodes = 4;
        MassMetric metric(V::Ones(1), V::Zero(1));
        auto gauge = emptyGauge(nodes, 1);
        std::vector<V> points(nodes, V::Ones(1));
        PotentialPathOptions options;
        options.duration = 4.;
        options.maximumIterations = 1;
        options.maximumStep = .2;
        options.forceTolerance = 1e-10;
        options.nativeJacobianRefinement = true;
        ReflectedSearchCache cache;
        bool converged = false;
        std::size_t calls = 0;
        for (; calls < 8 && !converged; ++calls) {
            const auto before = nativeValues;
            const auto result = optimizeReflectedPotentialPath(
                points, metric, potential, gauge, options, &cache);
            check(result.evaluations == nativeValues - before,
                  "Retained search algebra must preserve native evaluation "
                  "ownership");
            check(nativeValues - before >= nodes,
                  "Every retained-cache invocation must reevaluate the native "
                  "path");
            check(result.acceptedSteps == 1 || result.converged,
                  "The bounded harmonic step must make native progress");
            points.assign(result.path.begin(), result.path.begin() + nodes);
            converged = result.converged;
            if (converged)
                check(result.fullForce <= options.forceTolerance &&
                          result.fullStationarityQualified,
                      "Cache reuse must retain the full native stationarity "
                      "criterion");
        }
        check(
            converged && calls >= 4,
            "Repeated single-step calls must converge with native refinement");
        check(cache.factorizations() == 1 && cache.reuses() >= 3 &&
                  searchValues == nodes,
              "Cross-call reuse must retain one KKT matrix and one LU factor");
        check(nativeValues > searchValues,
              "Cached curvature must not replace fresh native Jacobian and "
              "trial evaluations");

        const auto beforeLocal = searchValues;
        auto localOptions = options;
        localOptions.maximumIterations = 8;
        const std::vector<V> seed(nodes, V::Ones(1));
        const auto local = optimizeReflectedPotentialPath(
            seed, metric, potential, gauge, localOptions);
        check(local.converged && local.fullForce <= options.forceTolerance &&
                  searchValues - beforeLocal == nodes,
              "The default local cache must preserve native convergence and "
              "search reuse");
        check((local.path.front() - points.front()).norm() < 1e-10,
              "Retained and local search caches must reach the same harmonic "
              "solution");

        auto expectRebuild = [&](const MassMetric& activeMetric,
                                 const PathConstraints& activeGauge,
                                 const PotentialPathOptions& controls,
                                 const PathPotential& owner,
                                 std::size_t count) {
            const auto factors = cache.factorizations(),
                       curvatures = searchValues, values = nativeValues;
            const std::vector<V> start(count,
                                       V::Ones(activeMetric.dimension()));
            const auto result = optimizeReflectedPotentialPath(
                start, activeMetric, owner, activeGauge, controls, &cache);
            check(cache.factorizations() == factors + 1 &&
                      searchValues - curvatures == count,
                  "A changed cache contract must rebuild its KKT matrix and LU "
                  "factor");
            check(
                result.evaluations == nativeValues - values &&
                    nativeValues > values,
                "A rebuilt search cache must retain native callback ownership");
        };
        cache.requestRefresh();
        expectRebuild(metric, gauge, options, potential, nodes);
        cache.invalidate();
        expectRebuild(metric, gauge, options, potential, nodes);

        auto changed = options;
        changed.duration = 5.;
        expectRebuild(metric, gauge, changed, potential, nodes);
        changed.hessianStep *= 2.;
        expectRebuild(metric, gauge, changed, potential, nodes);
        MassMetric heavier(V::Constant(1, 4.), V::Zero(1));
        expectRebuild(heavier, gauge, changed, potential, nodes);
        MassMetric shifted(V::Constant(1, 4.), V::Constant(1, .1));
        expectRebuild(shifted, gauge, changed, potential, nodes);

        auto constrained = gauge;
        constrained.normals.assign(nodes, M::Zero(1, 1));
        constrained.normals.front()(0, 0) = 1.;
        constrained.target = V::Zero(1);
        expectRebuild(shifted, constrained, changed, potential, nodes);
        constrained.target[0] = .1;
        expectRebuild(shifted, constrained, changed, potential, nodes);
        constrained.normals.front()(0, 0) = -1.;
        expectRebuild(shifted, constrained, changed, potential, nodes);

        const auto largerGauge = emptyGauge(nodes + 1, 1);
        expectRebuild(shifted, largerGauge, changed, potential, nodes + 1);
        MassMetric twoDimensions(V::Ones(2), V::Zero(2));
        const auto twoGauge = emptyGauge(nodes + 1, 2);
        expectRebuild(twoDimensions, twoGauge, changed, potential, nodes + 1);
        const PathPotential otherOwner = potential;
        expectRebuild(twoDimensions, twoGauge, changed, otherOwner, nodes + 1);

        const auto retainedFactors = cache.factorizations();
        auto direct = changed;
        direct.nativeJacobianRefinement = false;
        (void)optimizeReflectedPotentialPath(std::vector<V>(nodes, V::Ones(1)),
                                             metric, potential, gauge, direct,
                                             &cache);
        check(cache.needsRefresh() && cache.factorizations() == retainedFactors,
              "A non-refined search must invalidate rather than populate the "
              "retained GP cache");
        expectRebuild(twoDimensions, twoGauge, changed, otherOwner, nodes + 1);

        std::cout << "retained_factorizations=" << cache.factorizations()
                  << " retained_reuses=" << cache.reuses()
                  << " native_values=" << nativeValues
                  << " search_hessians=" << searchValues << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
