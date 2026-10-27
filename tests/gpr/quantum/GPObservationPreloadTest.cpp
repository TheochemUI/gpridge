// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("GP preload check " +
                                         std::to_string(checks));
        };
        auto rejected = [&](const auto& call) {
            bool refused = false;
            try {
                call();
            } catch (const std::exception&) {
                refused = true;
            }
            check(refused);
        };
        for (bool periodic: {false, true}) {
            gpr::AtomsConfiguration configuration;
            configuration.atoms_mov.type.resize(1, 1);
            configuration.atoms_mov.type.setZero();
            configuration.atoms_froz_active.positions.resize(1, 6);
            configuration.atoms_froz_active.positions << -3., 0., 0., 3., 0.,
                0.;
            configuration.atoms_froz_active.type.resize(1, 2);
            configuration.atoms_froz_active.type.setConstant(1);
            configuration.pairtype.resize(2, 2);
            configuration.pairtype << -1, 0, 0, -1;
            configuration.n_pt = 1;
            if (periodic) {
                configuration.cell[0] = 10.;
                configuration.cell[3] = 8.;
                configuration.cell[4] = 3.;
                configuration.cell[8] = 9.;
            }
            const gpr::geometry::PairBox box(configuration.cell);
            MassMetric metric(V::Constant(3, 2.), V::Zero(3));
            auto native = [&](const V& x) {
                double energy = 0;
                V g = V::Zero(3);
                for (double fixed: {-3., 3.}) {
                    const Eigen::Vector3d delta = box.displacement(
                        Eigen::Vector3d(fixed, 0., 0.), Eigen::Vector3d(x));
                    const double r = delta.norm();
                    energy += 1 / r;
                    g -= delta / (r * r * r);
                }
                return PotentialEvaluation{energy, metric.gradient(g)};
            };
            gpr::InputParameters p;
            p.jitter_sigma2.value = 1e-12;
            p.sigma2.value = 1e-12;
            p.magnSigma2.value = 1.;
            p.max_iter.value = 100;
            p.report_level.value = 0;
            p.optimization_alg.value = "SCG_opt";
            LineIntegralGPModel lazy(p, configuration, metric),
                direct(p, configuration, metric);
            V a(3), b(3), c(3);
            a << 1.1, .2, .3;
            b << 1.3, .4, .5;
            c << 1.2, .35, .6;
            const std::vector<V> q{metric.weighted(a), metric.weighted(b)};
            const std::vector<PotentialEvaluation> values{native(a), native(b)};
            rejected([&] { lazy.refit({}, {}); });
            rejected([&] { lazy.evaluate({q[0]}); });
            check(!lazy.prepareHessian(q[0]));
            check(lazy.addObservations(q, values) == 2);
            check(lazy.observations() == 2);
            check(lazy.hasObservation(q[0]));
            check(lazy.directionalPairTiles() == 0);
            check(!lazy.hyperparametersConverged());
            rejected([&] { lazy.evaluate({q[0]}); });
            check(!lazy.prepareHessian(q[0]));
            lazy.refit({}, {});
            direct.refit(q, values);
            auto same = [&]() {
                const auto x = lazy.evaluate({metric.weighted(c)}).front(),
                           y = direct.evaluate({metric.weighted(c)}).front();
                check(std::abs(x.energy - y.energy) < 1e-12);
                check((x.gradient - y.gradient).norm() < 1e-12);
            };
            same();
            check(bool(lazy.prepareHessian(q[0])));
            const auto tiles = lazy.directionalPairTiles();
            check(lazy.addObservations(q, values) == 0);
            check(lazy.directionalPairTiles() == tiles);
            same();
            if (periodic) {
                V shifted = a;
                shifted[0] += 26.;
                shifted[1] += 6.;
                check(lazy.addObservations({metric.weighted(shifted)},
                                           {native(a)}) == 0);
                same();
            }
            check(lazy.addObservations({metric.weighted(c)}, {native(c)}) == 1);
            check(lazy.observations() == 3);
            rejected([&] { lazy.evaluate({q[0]}); });
            check(!lazy.prepareHessian(q[0]));
            lazy.refit({}, {});
            direct.refit({metric.weighted(c)}, {native(c)});
            same();
            check(lazy.hasObservation(metric.weighted(c)));
        }
        std::cout << checks
                  << " deferred-fit, unchanged-data, stale-posterior and "
                     "periodic observation checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
