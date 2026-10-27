// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/LineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool yes) {
            ++checks;
            if (!yes)
                throw std::runtime_error("LI-NEB action check " +
                                         std::to_string(checks));
        };
        auto point = [](double x, double y) {
            V q(2);
            q << x, y;
            return q;
        };
        auto potential = [&](const std::vector<V>& q) {
            std::vector<PotentialEvaluation> v;
            for (const auto& p: q)
                v.push_back(
                    {2 - .4 * p[0] * p[0] + .3 * p[1] + .2 * p[1] * p[1],
                     point(-.8 * p[0], .3 + .4 * p[1])});
            return v;
        };
        const std::vector<V> q{point(-1, 0), point(-.5, .2), point(.5, .3),
                               point(1, 0)};
        const auto values = potential(q);
        const double energy = .1, spring = 1.3, hbar = .7;
        auto action = [&](const auto& p) {
            auto v = potential(p);
            v.front().energy = energy;
            v.back().energy = energy;
            return evaluateJacobiPath(p, v, energy).action;
        };
        const auto exact =
            evaluateLineIntegralNEB(q, values, energy, spring, 10, hbar,
                                    LineIntegralAction::LinearPotential);
        const auto original =
            evaluateLineIntegralNEB(q, values, energy, spring, 10, hbar);
        check(std::abs(exact.abbreviatedAction - action(q)) < 1e-13);
        check(exact.force.front() == original.force.front() &&
              exact.force.back() == original.force.back());
        for (std::size_t j = 1; j + 1 < q.size(); ++j) {
            V derivative(2);
            const double epsilon = 1e-6;
            for (int k = 0; k < 2; ++k) {
                auto plus = q, minus = q;
                plus[j][k] += epsilon;
                minus[j][k] -= epsilon;
                derivative[k] = (action(plus) - action(minus)) / (2 * epsilon);
            }
            const V tangent = detail::lineIntegralUnitTangent(q, values, j);
            const V reference =
                -(derivative - tangent.dot(derivative) * tangent) / hbar +
                spring * ((q[j + 1] - q[j]).norm() - (q[j] - q[j - 1]).norm()) *
                    tangent;
            check((exact.force[j] - reference).norm() < 2e-9);
        }
        std::vector<V> straight;
        for (int i = 0; i < 5; ++i)
            straight.push_back(point(i, 0));
        double trapezoidForce = 0;
        for (double gap: {1e-2, 1e-4, 1e-8, 1e-12}) {
            std::vector<PotentialEvaluation> v;
            for (int i = 0; i < 5; ++i)
                v.push_back({i == 2 ? gap : 1., point(0, .3)});
            const auto bounded = evaluateLineIntegralNEB(
                straight, v, 0, 1, 10, 1, LineIntegralAction::LinearPotential);
            check(bounded.force[2].norm() < .6);
            const auto singular = evaluateLineIntegralNEB(straight, v, 0);
            check(singular.force[2].norm() > trapezoidForce);
            trapezoidForce = singular.force[2].norm();
        }
        auto triangular = [&](double e) {
            LineIntegralNEBResult result;
            result.path = {V::Constant(1, e - 1), V::Zero(1),
                           V::Constant(1, 1 - e)};
            result.native = {
                {e, V::Ones(1)}, {1., V::Zero(1)}, {e, -V::Ones(1)}};
            result.state =
                evaluateLineIntegralNEB(result.path, result.native, e, 1, 10, 1,
                                        LineIntegralAction::LinearPotential);
            result.converged = result.state.maximumForce < 1e-12 &&
                               result.state.endpointEnergyError < 1e-12;
            return result;
        };
        for (double e: {.1, .4, .8}) {
            const auto result = triangular(e);
            check(result.converged);
            const auto orbit = lineIntegralOrbit(result, e, 16);
            const double eps = 1e-6;
            const double derivative =
                (triangular(e + eps).state.abbreviatedAction -
                 triangular(e - eps).state.abbreviatedAction) /
                (2 * eps);
            check(std::abs(orbit.abbreviatedAction -
                           2 * result.state.abbreviatedAction) < 1e-13);
            check(std::abs(2 * derivative + orbit.period) < 1e-9);
            check(std::abs(orbit.abbreviatedAction -
                           8 * std::sqrt(2.) / 3 * std::pow(1 - e, 1.5)) <
                  1e-13);
            check(std::abs(orbit.period - 4 * std::sqrt(2 * (1 - e))) < 1e-13);
        }
        bool refused = false;
        try {
            auto bad = values;
            bad[1].energy = energy;
            evaluateLineIntegralNEB(q, bad, energy, 1, 10, 1,
                                    LineIntegralAction::LinearPotential);
        } catch (const std::domain_error&) {
            refused = true;
        }
        check(refused);
        std::cout
            << checks
            << " exact-link finite differences, bounded interior derivatives, "
               "contour ownership and action-period checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
