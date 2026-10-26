// SPDX-License-Identifier: MIT
#include <array>
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        int checks = 0;
        auto check = [&](bool x) {
            ++checks;
            if (!x)
                throw std::runtime_error("LI guard " + std::to_string(checks));
        };
        MassMetric metric(V::Ones(9), V::Zero(9));
        V a(9), b(9);
        a << -3, 0, 0, 3, 0, 0, -1.2, .04, 0;
        b = a;
        b[6] = 1.2;
        gpr::neb::NEBPath band(a, b, 7, 2.);
        const auto seed = lineIntegralSIDPPSeed(band, 3, {0, 0, 1}, metric);
        check(seed.size() == 9);
        check(seed.front().isApprox(a, 1e-12));
        check(seed.back().isApprox(b, 1e-12));
        for (const auto& q: seed) {
            check(q.head(6).isApprox(a.head(6), 1e-12));
            check(q.allFinite());
        }
        struct StaleModel {
            std::size_t calls{};
            void refit(const std::vector<V>&,
                       const std::vector<PotentialEvaluation>&)
            {
                ++calls;
            }
            std::vector<PotentialEvaluation> evaluate(const std::vector<V>&)
            {
                throw std::runtime_error("Unexpected surrogate prediction");
            }
        } model;
        std::size_t calls = 0;
        auto potential = [&](const auto& q) {
            std::vector<PotentialEvaluation> values;
            calls += q.size();
            for (const auto& p: q) {
                V g(9);
                g.setZero();
                g[6] = -p[6];
                g[7] = 4 * p[7];
                g[8] = 4 * p[8];
                values.push_back(
                    {1 - .5 * p[6] * p[6] + 2 * (p[7] * p[7] + p[8] * p[8]),
                     g});
            }
            return values;
        };
        GPLineIntegralNEBOptions options;
        options.maximumOuterIterations = 0;
        const auto refused =
            optimizeGPLineIntegralNEB(seed, potential, model, options);
        check(!refused.native.converged);
        check(model.calls == 0);
        check(refused.native.evaluations == calls);
        check(refused.native.state.maximumForce > options.path.forceTolerance);
        // A nonstationary native path has no certified period or rate seed.
        bool rejected = false;
        try {
            lineIntegralOrbit(refused.native, 0., 64);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected);
        const double c = .2;
        auto curved = [&](const std::vector<V>& q) {
            std::vector<PotentialEvaluation> values;
            for (const auto& p: q) {
                const double u = 1 - .5 * p[0] * p[0], z = p[1] - c * u;
                V g(2);
                g << -p[0] + 4 * c * p[0] * z, 4 * z;
                values.push_back({u + 2 * z * z, g});
            }
            return values;
        };
        std::vector<V> initial;
        for (int j = 0; j < 17; ++j) {
            V p(2);
            p << -1.4 + 2.8 * j / 16., .08;
            initial.push_back(p);
        }
        LineIntegralNEBOptions o;
        o.spring = 2;
        o.contour = 5;
        const auto path = optimizeLineIntegralNEB(initial, curved, o);
        std::cout << "curved_converged=" << path.converged
                  << " native_calls=" << path.evaluations
                  << " residual=" << path.state.maximumForce
                  << " midpoint=" << path.path[8].transpose()
                  << " failure=" << path.failure << '\n';
        check(path.converged);
        check(path.path[8][1] > 0);
        check(path.path[8][1] < c);
        const auto orbit = lineIntegralOrbit(path, 0., 64);
        check(orbit.period > 0);
        check(orbit.abbreviatedAction > 0);
        // Unequal chord lengths distinguish raw-chord and unit-chord tangents.
        std::vector<V> corner(3, V(2));
        corner[0] << -1, 0;
        corner[1] << 0, .2;
        corner[2] << 2, 1;
        V gradient(2);
        gradient << .3, -.7;
        for (const auto energies: {std::array<double, 3>{.2, 3., .5},
                                   std::array<double, 3>{.5, 3., .2},
                                   std::array<double, 3>{2., 1., 3.},
                                   std::array<double, 3>{1., 3., 1.},
                                   std::array<double, 3>{.2, 1., 3.},
                                   std::array<double, 3>{3., 1., .2}}) {
            std::vector<PotentialEvaluation> measured;
            for (double energy: energies)
                measured.push_back({energy, gradient});
            const V minus = corner[1] - corner[0], plus = corner[2] - corner[1];
            V tangent(2);
            if (energies[0] < energies[1] && energies[1] < energies[2])
                tangent = plus;
            else if (energies[2] < energies[1] && energies[1] < energies[0])
                tangent = minus;
            else {
                const double high =
                    std::max(std::abs(energies[2] - energies[1]),
                             std::abs(energies[0] - energies[1]));
                const double low =
                    std::min(std::abs(energies[2] - energies[1]),
                             std::abs(energies[0] - energies[1]));
                if (energies[2] > energies[0])
                    tangent = high * plus + low * minus;
                else
                    tangent = low * plus + high * minus;
            }
            tangent.normalize();
            // Momenta at every image, the endpoints included: the trapezoid
            // action sum_j hbar (xi_j + xi_{j+1}) L_j / 2 differentiates to
            // averaged momenta on each chord.
            const double hbar = .7, spring = 2.;
            const double xiLeft = std::sqrt(2 * energies[0]) / hbar,
                         xi = std::sqrt(2 * energies[1]) / hbar,
                         xiRight = std::sqrt(2 * energies[2]) / hbar;
            const V descent = -.5 * (minus.norm() + plus.norm()) /
                                  (hbar * hbar * xi) * gradient -
                              .5 * (xi + xiLeft) * minus.normalized() +
                              .5 * (xiRight + xi) * plus.normalized();
            const V expected = descent - descent.dot(tangent) * tangent +
                               spring * (plus.norm() - minus.norm()) * tangent;
            const auto evaluated =
                evaluateLineIntegralNEB(corner, measured, 0., spring, 5., hbar);
            check((evaluated.force[1] - expected).norm() < 2e-14);
        }
        std::cout << checks
                  << " SIDPP, fixed atoms, native refusal and corner-cutting "
                     "checks pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
