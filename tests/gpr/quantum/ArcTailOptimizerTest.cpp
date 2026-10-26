// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>

#include "gpr/quantum/ArcTailOptimizer.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        double coarseError = 0;
        std::size_t checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Arc-tail optimizer check " +
                                         std::to_string(checks));
        };
        for (int n: {17, 33, 65}) {
            const double radius = .01,
                         duration = 4 * std::acosh(std::sqrt(1 / radius));
            std::vector<double> weights(n - 1, 1. / (n - 1));
            const ArcTailAction action(M::Identity(1, 1), 150.,
                                       .06465415129579072, weights);
            std::vector<V> seed;
            for (int j = 0; j < n; ++j) {
                const double t = (double(j) / (n - 1) - .5) * duration;
                seed.push_back(
                    V::Constant(1, 1 / std::pow(std::cosh(t / 2), 2)));
            }
            PathConstraints cuts;
            cuts.normals.assign(n, M::Zero(1, 2));
            cuts.normals.front()(0, 0) = 1;
            cuts.normals.back()(0, 1) = 1;
            cuts.target = V::Constant(2, radius);
            ArcTailPotential potential;
            std::size_t calls = 0, retained = 0;
            potential.evaluate = [&](const std::vector<V>& q) {
                std::vector<PotentialEvaluation> values;
                for (const auto& p: q) {
                    const double x = p[0];
                    values.push_back({.5 * x * x * (1 - x),
                                      V::Constant(1, x - 1.5 * x * x)});
                    ++calls;
                }
                return values;
            };
            potential.searchHessians = [](const std::vector<V>& q) {
                std::vector<M> h;
                for (const auto& p: q)
                    h.push_back(M::Constant(1, 1, 1 - 3 * p[0]));
                return h;
            };
            ArcTailSearchOptions options;
            options.requireFullStationarity = false;
            options.forceTolerance = 2e-9;
            options.energyTolerance = 2e-11;
            options.maximumStep = .2;
            const auto result =
                optimizeArcTail(action, seed, duration, cuts, potential,
                                options, [&](const auto&) { ++retained; });
            std::cout << "nodes=" << n << " action=" << result.evaluation.action
                      << " force=" << result.conditionalForce
                      << " energy=" << result.energyResidual
                      << " failure=" << result.failure << '\n';
            check(result.converged);
            check(result.conditionalStationarityQualified);
            check(!result.fullStationarityQualified);
            check(result.conditionalForce <= options.forceTolerance &&
                  result.energyResidual <= options.energyTolerance);
            check(result.evaluations == calls);
            check(retained == result.acceptedSteps + 1);
            check(std::abs(result.path.front()[0] - radius) < 1e-12 &&
                  std::abs(result.path.back()[0] - radius) < 1e-12);
            check(result.arcDuration > 0 && result.arcDuration < 150.);
            const double error = std::abs(result.evaluation.action - 8. / 15);
            if (n == 17) {
                coarseError = error;
                check(error < .02);
            } else
                check(error < coarseError);
            if (n == 65) check(error < .002);
        }
        std::cout << checks
                  << " cubic bounce, action convergence, energy matching, "
                     "owned callbacks and cut-force distinction checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
