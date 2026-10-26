// SPDX-License-Identifier: MIT
#include <iomanip>
#include <iostream>

#include "gpr/quantum/JacobiAction.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Jacobi check " +
                                         std::to_string(checks));
        };
        auto close = [&](double a, double b, double tolerance) {
            check(std::abs(a - b) < tolerance);
        };
        V left(2), right(2);
        left << .2, -.3;
        right << 1.1, .4;
        auto potential = [](const V& q) {
            return PotentialEvaluation{1. + .3 * q.squaredNorm(), V(.6 * q)};
        };
        const auto result =
            jacobiSegment(left, right, potential(left), potential(right), .2);
        const double eps = 1e-6;
        for (int side = 0; side < 2; ++side)
            for (int coordinate = 0; coordinate < 2; ++coordinate) {
                auto a = left, b = right;
                (side ? b : a)[coordinate] += eps;
                const double plus =
                    jacobiSegment(a, b, potential(a), potential(b), .2).action;
                a = left;
                b = right;
                (side ? b : a)[coordinate] -= eps;
                const double minus =
                    jacobiSegment(a, b, potential(a), potential(b), .2).action;
                close((plus - minus) / (2 * eps),
                      (side ? result.rightGradient
                            : result.leftGradient)[coordinate],
                      2e-9);
            }
        close((jacobiSegment(left, right, potential(left), potential(right),
                             .2 + eps)
                   .action -
               jacobiSegment(left, right, potential(left), potential(right),
                             .2 - eps)
                   .action) /
                  (2 * eps),
              -result.traversalTime, 2e-9);
        const auto reverse =
            jacobiSegment(right, left, potential(right), potential(left), .2);
        close(reverse.action, result.action, 1e-14);
        close((reverse.leftGradient - result.rightGradient).norm(), 0, 1e-14);
        const V zero = V::Zero(1), one = V::Ones(1);
        const auto flat = jacobiSegment(zero, one, {2., zero}, {2., zero}, 0.);
        close(flat.action, 2., 1e-14);
        close(flat.traversalTime, .5, 1e-14);
        const auto turn = jacobiSegment(zero, one, {0., zero}, {.5, zero}, 0.);
        close(turn.action, 2. / 3., 1e-14);
        close(turn.traversalTime, 2., 1e-14);
        for (double a: {1e-24, 1., 1e24}) {
            const auto link = jacobiSegment(zero, one, {a, zero},
                                            {a * (1 + 1e-12), zero}, 0.);
            check(std::abs(link.action / std::sqrt(2 * a) - 1) < 1e-12);
            check(std::abs(link.traversalTime * std::sqrt(2 * a) - 1) < 1e-12);
        }
        bool rejected = false;
        try {
            jacobiSegment(zero, one, {-.1, zero}, {1., zero}, 0.);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected);
        rejected = false;
        try {
            jacobiSegment(zero, one, {0., zero}, {0., zero}, 0.);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected);
        double previous = 1.;
        std::cout << std::setprecision(16);
        for (int n: {17, 33, 65, 129}) {
            std::vector<V> points;
            std::vector<PotentialEvaluation> native;
            for (int j = 0; j < n; ++j) {
                const double q = double(j) / (n - 1);
                points.push_back(V::Constant(1, q));
                native.push_back(
                    {.5 * q * q * (1 - q), V::Constant(1, q - 1.5 * q * q)});
            }
            const auto path = evaluateJacobiPath(points, native, 0.);
            const double action = 2 * path.action,
                         error = std::abs(action - 8. / 15);
            std::cout << "native_nodes=" << n << " bounce_action=" << action
                      << " exact_action=" << 8. / 15
                      << " absolute_error=" << error << '\n';
            check(error < previous);
            previous = error;
            if (n == 17) check(error < .01);
            if (n == 65) check(error < .001);
        }
        std::cout << checks
                  << " endpoint, energy derivative, turning point and cubic "
                     "action convergence checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
