// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/ReflectedPotentialPath.h"
using namespace gpr::quantum;
int main()
{
    try {
        using V = Eigen::VectorXd;
        using M = Eigen::MatrixXd;
        std::size_t checks = 0;
        auto check = [&](bool value, const char* reason) {
            ++checks;
            if (!value) throw std::runtime_error(reason);
        };
        PathPotential potential;
        potential.evaluate = [](const V& x) {
            const double a = x[0] * x[0] - 1;
            return PotentialEvaluation{a * a,
                                       (V(1) << 4 * x[0] * a).finished()};
        };
        potential.hessian = [](const V& x) {
            return M::Constant(1, 1, 12 * x[0] * x[0] - 4);
        };
        for (std::size_t full: {16, 32}) {
            MassMetric metric(V::Ones(1), V::Zero(1));
            std::vector<V> initial;
            PathConstraints gauge;
            gauge.target = V::Zero(0);
            for (std::size_t j = 0; j < full / 2; ++j) {
                initial.push_back(V::Constant(
                    1, .5 * std::cos(2 * std::acos(-1.) * (j + .5) / full)));
                gauge.normals.push_back(M(1, 0));
            }
            PotentialPathOptions options;
            options.duration = 3.3;
            options.maximumStep = .2;
            options.forceTolerance = 1e-10;
            const auto result = optimizeReflectedPotentialPath(
                initial, metric, potential, gauge, options);
            check(result.converged,
                  "Reflected quartic orbit must converge on the native force");
            check(result.path.size() == full,
                  "Reflected reconstruction must have the full bead count");
            check(result.path.front()[0] > .1 && result.path[full / 2][0] < -.1,
                  "Reflected branch must remain noncollapsed");
            double action = 0, force = 0;
            const double h = options.duration / full;
            for (std::size_t j = 0; j < full; ++j) {
                const auto next = (j + 1) % full, prev = (j + full - 1) % full;
                check(
                    (result.path[j] - result.path[full - 1 - j]).norm() < 1e-14,
                    "Time reflection must be exact");
                const auto value = potential.evaluate(result.path[j]);
                const V gradient =
                    value.gradient + (2 * result.path[j] - result.path[prev] -
                                      result.path[next]) /
                                         (h * h);
                force = std::max(force, gradient.norm());
                action += h * value.energy +
                          (result.path[next] - result.path[j]).squaredNorm() /
                              (2 * h);
            }
            check(force < 1e-10,
                  "Reconstructed orbit must satisfy independent full-ring "
                  "equations");
            check(std::abs(action - result.action) < 1e-12,
                  "Half-ring action must match the independent full ring");
            check(result.action < options.duration,
                  "Nonzero instanton must improve on the collapsed saddle "
                  "action");
        }
        std::cout << checks
                  << " reflected native quartic, full-ring force, phase chart "
                     "and action checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
