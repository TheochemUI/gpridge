// SPDX-License-Identifier: MIT
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>

#include "gpr/quantum/ArcTailForceGradient.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

namespace {
int checks = 0;
void check(bool value)
{
    ++checks;
    if (!value)
        throw std::runtime_error("Arc force-gradient check " +
                                 std::to_string(checks));
}
void reject(const std::function<void()> &call)
{
    bool rejected = false;
    try {
        call();
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected);
}
M well()
{
    M result(2, 2);
    result << 1., .2, .2, 2.;
    return result;
}
PotentialEvaluation value(const V &q)
{
    const double x = q[0], y = q[1];
    V g = well() * q;
    g[0] += .4 * x * x * x + .05 * y * y;
    g[1] += -.6 * y * y + .1 * x * y;
    return {.5 * q.dot(well() * q) + .1 * std::pow(x, 4) - .2 * std::pow(y, 3) +
                .05 * x * y * y,
            g};
}
M curvature(const V &q)
{
    M result = well();
    result(0, 0) += 1.2 * q[0] * q[0];
    result(0, 1) += .1 * q[1];
    result(1, 0) += .1 * q[1];
    result(1, 1) += -1.2 * q[1] + .1 * q[0];
    return result;
}
std::vector<PotentialEvaluation> values(const std::vector<V> &q)
{
    std::vector<PotentialEvaluation> result;
    for (const auto &point: q)
        result.push_back(value(point));
    return result;
}
}  // namespace

int main()
{
    try {
        const ArcTailAction action(well(), 4., .06465415129579072,
                                   {.2, .3, .5});
        const std::vector<V> q{
            Eigen::Vector2d(.2, .3), Eigen::Vector2d(.4, -.2),
            Eigen::Vector2d(.1, .5), Eigen::Vector2d(-.3, .2)};
        constexpr double duration = 1.3, epsilon = 1e-6;
        const auto native = values(q);
        ArcTailSearchOptions options;
        ArcTailPotential physical;
        physical.physicalHessianActions = [](const auto &points,
                                             const auto &directions) {
            std::vector<V> result;
            for (std::size_t j = 0; j < points.size(); ++j)
                result.push_back(curvature(points[j]) * directions[j]);
            return result;
        };
        std::size_t ownedValues = 0, ownedBatches = 0;
        auto owned = [&](const std::vector<V> &points) {
            ownedValues += points.size();
            ++ownedBatches;
            return values(points);
        };
        const auto exact = prepareArcTailForceGradient(
            action, q, duration, native, physical, options, owned);
        check(exact.enabled && !exact.usedFiniteDifferences);
        check(exact.physicalHessianActionRequests == q.size());
        check(ownedValues == 0 && ownedBatches == 0);
        for (std::size_t j = 0; j < q.size(); ++j) {
            const V r = native[j].gradient - well() * q[j];
            check((exact.residualResponses[j] - (curvature(q[j]) - well()) * r)
                      .norm() < 1e-13);
        }
        ArcTailPotential numerical;
        numerical.searchHessians = [](const auto &) -> std::vector<M> {
            throw std::runtime_error(
                "Search curvature cannot supply a physical derivative");
        };
        const auto finiteDifference = prepareArcTailForceGradient(
            action, q, duration, native, numerical, options, owned);
        check(finiteDifference.usedFiniteDifferences);
        check(ownedValues == 4 * q.size() && ownedBatches == 2);
        check(finiteDifference.maximumForceDifference <=
              .1 * options.forceTolerance);
        for (std::size_t j = 0; j < q.size(); ++j)
            check((finiteDifference.residualResponses[j] -
                   exact.residualResponses[j])
                      .norm() < 1e-8);

        std::vector<M> search;
        for (const auto &point: q)
            search.push_back(curvature(point));
        const auto base = evaluateArcTailForceGradient(action, q, native,
                                                       duration, exact, search);
        check(!base.fluctuationHessianPhysical);
        const auto approximate = evaluateArcTailForceGradient(
            action, q, native, duration, finiteDifference, search);
        check(std::abs(base.action - approximate.action) < 1e-12);
        for (std::size_t j = 0; j < q.size(); ++j)
            check((base.gradient[j] - approximate.gradient[j]).norm() < 1e-8);

        auto evaluate = [&](const std::vector<V> &points, double time) {
            const auto measured = values(points);
            const auto data = prepareArcTailForceGradient(
                action, points, time, measured, physical, options, owned);
            return evaluateArcTailForceGradient(action, points, measured, time,
                                                data);
        };
        for (std::size_t j = 0; j < q.size(); ++j) {
            for (Eigen::Index a = 0; a < 2; ++a) {
                auto positive = q, negative = q;
                positive[j][a] += epsilon;
                negative[j][a] -= epsilon;
                const auto plus = evaluate(positive, duration);
                const auto minus = evaluate(negative, duration);
                check(std::abs((plus.action - minus.action) / (2 * epsilon) -
                               base.gradient[j][a]) < 2e-8);
                check(
                    std::abs((plus.durationGradient - minus.durationGradient) /
                                 (2 * epsilon) -
                             base.durationCrossGradient[j][a]) < 2e-8);
            }
        }
        const auto longer = evaluate(q, duration + epsilon);
        const auto shorter = evaluate(q, duration - epsilon);
        check(std::abs((longer.action - shorter.action) / (2 * epsilon) -
                       base.durationGradient) < 2e-8);
        check(std::abs((longer.durationGradient - shorter.durationGradient) /
                           (2 * epsilon) -
                       base.durationHessian) < 2e-8);
        for (std::size_t j = 0; j < q.size(); ++j)
            check(((longer.gradient[j] - shorter.gradient[j]) / (2 * epsilon) -
                   base.durationCrossGradient[j])
                      .norm() < 2e-8);

        auto stale = q;
        stale[0][0] += .1;
        reject([&] {
            evaluateArcTailForceGradient(action, stale, values(stale), duration,
                                         exact);
        });
        reject([&] {
            evaluateArcTailForceGradient(action, q, native, duration + .1,
                                         exact);
        });
        auto malformed = physical;
        malformed.physicalHessianActions = [](const auto &, const auto &) {
            return std::vector<V>{};
        };
        reject([&] {
            prepareArcTailForceGradient(action, q, duration, native, malformed,
                                        options, owned);
        });
        auto invalid = options;
        invalid.physicalHessianStep = 0;
        reject([&] {
            prepareArcTailForceGradient(action, q, duration, native, numerical,
                                        invalid, owned);
        });
        reject([&] {
            prepareArcTailForceGradient(
                action, q, duration, native, numerical, options,
                [](const auto &) {
                    return std::vector<PotentialEvaluation>{};
                });
        });

        auto uncorrected = options;
        uncorrected.referenceForceGradient = false;
        const auto disabled = prepareArcTailForceGradient(
            action, q, duration, native, numerical, uncorrected, owned);
        const auto ordinary = evaluateArcTailForceGradient(
            action, q, native, duration, disabled, search);
        const auto independent = action.evaluate(q, native, duration, search);
        check(!disabled.enabled);
        check(std::abs(ordinary.action - independent.action) < 1e-14);
        check(std::abs(ordinary.durationGradient -
                       independent.durationGradient) < 1e-14);
        for (std::size_t j = 0; j < q.size(); ++j)
            check((ordinary.gradient[j] - independent.gradient[j]).norm() <
                  1e-14);
        std::cout << checks
                  << " physical Hessian-action, owned difference, corrected "
                     "derivative and provenance checks pass\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
