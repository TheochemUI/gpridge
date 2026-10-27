// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool yes) {
            ++checks;
            if (!yes)
                throw std::runtime_error("Local GP check " +
                                         std::to_string(checks));
        };
        auto refuses = [&](const auto& call) {
            bool no = false;
            try {
                call();
            } catch (const std::exception&) {
                no = true;
            }
            check(no);
        };
        for (bool periodic: {false, true}) {
            gpr::AtomsConfiguration config;
            config.atoms_mov.type.resize(1, 1);
            config.atoms_mov.type.setZero();
            config.atoms_froz_active.positions.resize(1, 6);
            config.atoms_froz_active.positions << -3., 0., 0., 3., 0., 0.;
            config.atoms_froz_active.type.resize(1, 2);
            config.atoms_froz_active.type.setConstant(1);
            config.pairtype.resize(2, 2);
            config.pairtype << -1, 0, 0, -1;
            config.n_pt = 1;
            if (periodic) {
                config.cell[0] = 10.;
                config.cell[3] = 8.;
                config.cell[4] = 3.;
                config.cell[8] = 9.;
            }
            const gpr::geometry::PairBox box(config.cell);
            MassMetric metric(V::Constant(3, 2.), V::Zero(3));
            auto native = [&](const V& x) {
                double energy = 0;
                V gradient = V::Zero(3);
                for (double fixed: {-3., 3.}) {
                    const Eigen::Vector3d delta = box.displacement(
                        Eigen::Vector3d(fixed, 0., 0.), Eigen::Vector3d(x));
                    const double r = delta.norm();
                    energy += 1 / r;
                    gradient -= delta / (r * r * r);
                }
                return PotentialEvaluation{energy, metric.gradient(gradient)};
            };
            std::vector<V> q;
            std::vector<PotentialEvaluation> measured;
            for (int j = 0; j < 9; ++j) {
                V x(3);
                x << -1. + .25 * j, .25, .5;
                q.push_back(metric.weighted(x));
                measured.push_back(native(x));
            }
            gpr::InputParameters p;
            p.jitter_sigma2.value = 1e-12;
            p.sigma2.value = 1e-12;
            p.magnSigma2.value = 1.;
            p.max_iter.value = 20;
            p.report_level.value = 0;
            p.optimization_alg.value = "SCG_opt";
            LineIntegralGPModel bounded(p, config, metric),
                reference(p, config, metric);
            check(bounded.addObservations(q, measured) == 9);
            V first = q.front();
            if (periodic) {
                V lattice(3);
                lattice << 26., 6., 0.;
                first += metric.weighted(lattice);
            }
            bounded.refitLocal({first, q.back()},
                               {measured.front(), measured.back()}, 6);
            check(bounded.observations() == 9);
            check(bounded.fittedObservations() == 6);
            check(bounded.hasFittedObservation(first));
            check(bounded.hasFittedObservation(q.back()));
            check(bounded.hasObservation(q[4]));
            check(!bounded.hasFittedObservation(q[4]));
            std::vector<V> selected;
            std::vector<PotentialEvaluation> selectedValues;
            for (int index: {0, 8, 1, 7, 2, 6}) {
                selected.push_back(q[index]);
                selectedValues.push_back(measured[index]);
            }
            reference.refit(selected, selectedValues);
            V x(3);
            x << .2, .35, .6;
            const V query = metric.weighted(x);
            const auto actual = bounded.evaluate({query}).front(),
                       expected = reference.evaluate({query}).front();
            check(std::abs(actual.energy - expected.energy) < 1e-12);
            check((actual.gradient - expected.gradient).norm() < 1e-12);
            V direction(3);
            direction << .3, -.4, .5;
            V a, b;
            check(bounded.prepareHessian(query)(direction, a));
            check(reference.prepareHessian(query)(direction, b));
            check((a - b).norm() < 1e-12);
            check(bounded.addObservations({query}, {native(x)}) == 1);
            check(bounded.observations() == 10);
            refuses([&] { bounded.evaluate({query}); });
            check(!bounded.prepareHessian(query));
            bounded.refitLocal({q[4]}, {measured[4]}, 3);
            check(bounded.fittedObservations() == 3);
            check(bounded.hasFittedObservation(q[4]));
            check(bounded.hasObservation(q.front()) &&
                  bounded.hasObservation(q.back()));
            refuses([&] {
                bounded.refitLocal({q.front(), q.back()},
                                   {measured.front(), measured.back()}, 1);
            });
            bounded.refit({}, {});
            check(bounded.fittedObservations() == 10);
            check(bounded.observations() == 10);
        }
        std::cout << checks
                  << " bounded posterior, independent fit, periodic "
                     "mandatory-site and complete native archive checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
