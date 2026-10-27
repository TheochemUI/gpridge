// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        int checks = 0;
        auto check = [&](bool ok) {
            ++checks;
            if (!ok)
                throw std::runtime_error("GP membership check " +
                                         std::to_string(checks));
        };
        for (int boundary: {0, 1, 2}) {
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
            if (boundary) {
                configuration.cell[0] = 10.;
                configuration.cell[3] = 8.;
                configuration.cell[4] = 3.;
            }
            if (boundary == 2) configuration.cell[8] = 9.;
            const gpr::geometry::PairBox box(configuration.cell);
            V center(3);
            center << .4, .5, .6;
            MassMetric metric(V::Constant(3, 2.), center);
            auto native = [&](const V& x) {
                double energy = 0;
                V gradient = V::Zero(3);
                for (double fixed: {-3., 3.}) {
                    const Eigen::Vector3d origin(fixed, 0., 0.);
                    const Eigen::Vector3d delta =
                        box.displacement(origin, Eigen::Vector3d(x));
                    const double r = delta.norm();
                    energy += 1 / r;
                    gradient -= delta / (r * r * r);
                }
                return PotentialEvaluation{energy, metric.gradient(gradient)};
            };
            gpr::InputParameters parameters;
            parameters.jitter_sigma2.value = 1e-12;
            parameters.sigma2.value = 1e-12;
            parameters.magnSigma2.value = 1.;
            parameters.max_iter.value = 100;
            parameters.report_level.value = 0;
            parameters.optimization_alg.value = "SCG_opt";
            LineIntegralGPModel model(parameters, configuration, metric);
            const auto& query = model;
            V first(3), second(3), lattice(3), open(3);
            first << 1.1, .2, .3;
            second << 1.3, .4, .5;
            lattice << 26., 6., 0.;
            open << 0., 0., 9.;
            check(!query.hasObservation(metric.weighted(first)));
            model.refit({metric.weighted(first), metric.weighted(second)},
                        {native(first), native(second)});
            check(query.hasObservation(metric.weighted(first)));
            check(query.hasObservation(metric.weighted(second)));
            check(query.hasObservation(metric.weighted(first + lattice)) ==
                  (boundary != 0));
            check(query.hasObservation(metric.weighted(first + open)) ==
                  (boundary == 2));
            V distinct = first;
            distinct[0] += .01;
            check(!query.hasObservation(metric.weighted(distinct)));
            V rounded = first;
            rounded[0] += 5e-13;
            check(query.hasObservation(metric.weighted(rounded)));
            check(query.observations() == 2);
        }
        std::cout << checks
                  << " periodic GP training-membership and held-out geometry "
                     "checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
