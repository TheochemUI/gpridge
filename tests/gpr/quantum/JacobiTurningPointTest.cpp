// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/JacobiTurningPoint.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        int checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Turning check " +
                                         std::to_string(checks));
        };
        V a(2), b(2);
        a << .8, 1.6;
        b << 1.3, 2.6;
        std::size_t calls = 0;
        auto native = [&](const V& q) {
            ++calls;
            const double x = q[0], y = q[1] - 2 * x;
            V g(2);
            g << x - 1.5 * x * x - .8 * y, .4 * y;
            return PotentialEvaluation{.5 * x * x * (1 - x) + .2 * y * y, g};
        };
        const auto root = findJacobiTurningPoint(a, b, 0., native, 1e-12, 32);
        check(root.converged);
        check(root.energyResidual <= 1e-12);
        check(root.evaluations == calls);
        check(calls <= 12);
        check(std::abs(root.point[0] - 1) < 1e-11);
        check(std::abs(root.point[1] - 2) < 2e-11);
        check(root.parameter > 0 && root.parameter < 1);
        check(root.bracketWidth > 0);
        check(root.failure.empty());
        const auto reverse =
            findJacobiTurningPoint(b, a, 0., native, 1e-12, 32);
        check(reverse.converged);
        check((reverse.point - root.point).norm() < 3e-11);
        const auto capped = findJacobiTurningPoint(a, b, 0., native, 1e-15, 2);
        check(!capped.converged);
        check(capped.evaluations == 2);
        check(!capped.failure.empty());
        bool rejected = false;
        try {
            findJacobiTurningPoint(a, .9 * a, 0., native);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected);
        V zero = V::Zero(1), one = V::Ones(1);
        const auto endpoint =
            findJacobiTurningPoint(zero, one, 0., [](const V& q) {
                return PotentialEvaluation{q[0], V::Ones(1)};
            });
        check(endpoint.converged);
        check(endpoint.evaluations == 2);
        check(endpoint.parameter == 0);
        // A flat endpoint derivative exercises bracket contraction instead of
        // Newton.
        const auto flat = findJacobiTurningPoint(
            zero, one, 0.,
            [](const V& q) {
                return PotentialEvaluation{std::pow(q[0], 3) - .125,
                                           V::Constant(1, 3 * q[0] * q[0])};
            },
            1e-12, 64);
        check(flat.converged);
        check(std::abs(flat.point[0] - .5) < 1e-10);
        std::cout << checks
                  << " native callback ownership, energy closure, reversal, "
                     "zero-slope safeguard and bounded failure checks pass; "
                     "cubic_calls="
                  << root.evaluations << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
