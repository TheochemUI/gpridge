// SPDX-License-Identifier: MIT
#include <chrono>
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool value, const char* message) {
            ++checks;
            if (!value) throw std::runtime_error(message);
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
            gpr::InputParameters p;
            p.jitter_sigma2.value = 1e-12;
            p.sigma2.value = 1e-12;
            p.magnSigma2.value = 1.;
            p.max_iter.value = 100;
            p.report_level.value = 0;
            p.optimization_alg.value = "MAP_LBFGS_opt";
            LineIntegralGPModel model(p, config, metric);
            V a(3), b(3), c(3), e(3);
            a << 1.1, .2, .3;
            b << 1.3, .4, .5;
            c << 1.2, .35, .6;
            e << 1.15, .3, .55;
            const auto qa = metric.weighted(a), qb = metric.weighted(b),
                       qc = metric.weighted(c), qe = metric.weighted(e);
            const auto started = std::chrono::steady_clock::now();
            check(!model.refitWithActiveResidual({qa, qb},
                                                 {native(a), native(b)}, 2, 1),
                  "Cold model must fit its background");
            check(!model.hasConditionedResidual(),
                  "Cold fit cannot report a correction");
            check(model.addObservations({qc}, {native(c)}) == 1,
                  "Returned native data must enter the complete archive");
            check(!model.prepareHessian(qc),
                  "Unfitted returned data must invalidate predictions");
            check(model.refitWithActiveResidual({qc}, {native(c)}, 2, 1),
                  "Appended site must use the conditioned residual");
            check(model.hasConditionedResidual(),
                  "Conditioned posterior must be reported");
            check(model.observations() == 3 && model.fittedObservations() == 3,
                  "Background and appended site must remain owned");
            const std::vector<V> queries{qa, qb, qc};
            const std::vector<PotentialEvaluation> expected{
                native(a), native(b), native(c)};
            const auto actual = model.evaluate(queries);
            for (std::size_t j = 0; j < queries.size(); ++j) {
                check(std::abs(actual[j].energy - expected[j].energy) < 1e-4,
                      "Conditioning must retain measured energies");
                check((actual[j].gradient - expected[j].gradient).norm() < 1e-4,
                      "Conditioning must retain measured gradients");
            }
            V direction(3);
            direction << .3, -.4, .5;
            V response;
            check(model.prepareHessian(qc)(direction, response),
                  "Conditioned Hessian action must exist");
            const double h = 1e-5;
            const auto probes =
                model.evaluate({V(qc + h * direction), V(qc - h * direction)});
            const V difference =
                (probes[0].gradient - probes[1].gradient) / (2 * h);
            check(
                (response - difference).norm() < 1e-5,
                "Conditioned Hessian must differentiate its scalar posterior");
            if (periodic) {
                V lattice(3);
                lattice << 26., 6., 0.;
                check(model.addObservations({V(qc + metric.weighted(lattice))},
                                            {native(c)}) == 0,
                      "Periodic copies cannot add residual observations");
            }
            check(!model.refitWithActiveResidual({qe}, {native(e)}, 2, 1),
                  "Exhausted suffix budget must request a full bounded fit");
            check(!model.hasConditionedResidual(),
                  "Full refit must release the correction");
            check(model.observations() == 4 && model.fittedObservations() == 2,
                  "Full archive must survive bounded refitting");
            check(model.hasFittedObservation(qe),
                  "Current native site must survive bounded refitting");
            LineIntegralGPModel rejected(p, config, metric);
            rejected.refitWithActiveResidual({qa, qb}, {native(a), native(b)},
                                             2, 1);
            rejected.addObservations({qc}, {native(c)});
            check(rejected.refitWithActiveResidual(
                      {qa, qb}, {native(a), native(b)}, 2, 1),
                  "Rejected native probes must condition the model at an "
                  "unchanged accepted path");
            check(rejected.hasFittedObservation(qc) &&
                      rejected.fittedObservations() == 3,
                  "A returned rejected probe must enter the correction factor");
            const auto returned = rejected.evaluate({qc}).front();
            check((returned.gradient - native(c).gradient).norm() < 1e-4,
                  "Rejected probe gradients must be retained by the "
                  "conditioned posterior");
            std::cout << "periodic=" << periodic << " seconds="
                      << std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - started)
                             .count()
                      << '\n';
        }
        std::cout << checks
                  << " conditioned path, derivative, periodic ownership and "
                     "bounded-factor checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
