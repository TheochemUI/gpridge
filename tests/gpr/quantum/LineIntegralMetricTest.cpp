// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/LineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool yes) {
            ++checks;
            if (!yes)
                throw std::runtime_error("LI-NEB metric check " +
                                         std::to_string(checks));
        };
        auto reject = [&](const auto& call) {
            bool refused = false;
            try {
                call();
            } catch (const std::exception&) {
                refused = true;
            }
            check(refused);
        };
        auto point = [](double x, double y) {
            V q(2);
            q << x, y;
            return q;
        };
        const std::vector<V> q{point(-1, 0), point(-.4, .4), point(.3, .6),
                               point(1, 0)};
        std::vector<PotentialEvaluation> native;
        for (const auto& x: q)
            native.push_back(
                {1 + .2 * x[0] + .1 * x[1] * x[1], point(.2, .2 * x[1])});
        LineIntegralNEBOptions options;
        options.energy = .1;
        options.geometricPreconditioning = true;
        const auto raw = evaluateLineIntegralNEB(q, native, options.energy);
        const auto reference =
            lineIntegralSearchForces(q, native, raw, options);
        for (double hbar: {.06465415129579072, .7, 1., 10.}) {
            auto units = options;
            units.hbar = hbar;
            const auto state = evaluateLineIntegralNEB(
                q, native, units.energy, units.spring, units.contour, hbar);
            const auto search =
                lineIntegralSearchForces(q, native, state, units);
            for (std::size_t j = 0; j < q.size(); ++j) {
                check((search[j] - reference[j]).norm() < 1e-11);
                check(state.force[j].dot(search[j]) > 0);
            }
            check(search.front() == state.force.front() &&
                  search.back() == state.force.back());
            units.geometricPreconditioning = false;
            const auto unchanged =
                lineIntegralSearchForces(q, native, state, units);
            for (std::size_t j = 0; j < q.size(); ++j)
                check(unchanged[j] == state.force[j]);
        }
        M rotation(2, 2);
        rotation << std::cos(.37), -std::sin(.37), std::sin(.37), std::cos(.37);
        auto rotated = q;
        auto rotatedNative = native;
        for (std::size_t j = 0; j < q.size(); ++j) {
            rotated[j] = rotation * q[j];
            rotatedNative[j].gradient = rotation * native[j].gradient;
        }
        const auto rotatedState =
            evaluateLineIntegralNEB(rotated, rotatedNative, options.energy);
        const auto rotatedForce = lineIntegralSearchForces(
            rotated, rotatedNative, rotatedState, options);
        for (std::size_t j = 0; j < q.size(); ++j)
            check((rotatedForce[j] - rotation * reference[j]).norm() < 1e-11);
        auto zero = raw;
        for (auto& force: zero.force)
            force.setZero();
        const auto fixed = lineIntegralSearchForces(q, native, zero, options);
        for (const auto& force: fixed)
            check(force.norm() == 0);
        auto bad = native;
        bad[1].energy = options.energy;
        reject([&] { lineIntegralSearchForces(q, bad, raw, options); });
        auto wrong = raw;
        wrong.force[1] = V::Zero(1);
        reject([&] { lineIntegralSearchForces(q, native, wrong, options); });
        auto invalid = options;
        invalid.hbar = 0;
        reject([&] { lineIntegralSearchForces(q, native, raw, invalid); });
        std::cout << checks
                  << " raw-force identity, positive normal metric, Planck-unit "
                     "invariance, rotation and fixed-point checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
