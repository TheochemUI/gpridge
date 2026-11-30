// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/GPLineIntegralNEB.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;

int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool condition, const char* message) {
            ++checks;
            if (!condition) throw std::runtime_error(message);
        };
        auto rejects = [&](auto operation, const char* message) {
            bool rejected = false;
            try {
                operation();
            } catch (const std::logic_error&) {
                rejected = true;
            }
            check(rejected, message);
        };
        gpr::AtomsConfiguration configuration;
        configuration.atoms_mov.type.resize(1, 1);
        configuration.atoms_mov.type.setZero();
        configuration.atoms_froz_active.positions.resize(1, 6);
        configuration.atoms_froz_active.positions << -3., 0., 0., 3., 0., 0.;
        configuration.atoms_froz_active.type.resize(1, 2);
        configuration.atoms_froz_active.type.setConstant(1);
        configuration.pairtype.resize(2, 2);
        configuration.pairtype << -1, 0, 0, -1;
        configuration.n_pt = 1;
        for (auto& value: configuration.cell)
            value = 0.;
        const MassMetric metric(V::Constant(3, 2.), V::Zero(3));
        auto native = [&](const V& point) {
            double energy = 0;
            V gradient = V::Zero(3);
            for (double fixed: {-3., 3.}) {
                const V delta = point - (V(3) << fixed, 0., 0.).finished();
                const double radius = delta.norm();
                energy += 1 / radius;
                gradient -= delta / (radius * radius * radius);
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
        const V a = (V(3) << 1.1, .2, .3).finished(),
                b = (V(3) << 1.3, .4, .5).finished(),
                c = (V(3) << 1.2, .35, .6).finished();
        const V qa = metric.weighted(a), qb = metric.weighted(b),
                qc = metric.weighted(c);
        const std::vector<V> initial{qa, qb};
        const std::vector<PotentialEvaluation> values{native(a), native(b)};
        auto finiteVariances = [&](const auto& variance) {
            for (const auto& point: variance)
                if (!std::isfinite(point.energy) || point.energy < 0 ||
                    !std::isfinite(point.massGradientTrace) ||
                    point.massGradientTrace < 0 ||
                    !std::isfinite(point.cartesianGradientTrace) ||
                    point.cartesianGradientTrace < 0 ||
                    std::abs(2 * point.massGradientTrace -
                             point.cartesianGradientTrace) >
                        1e-12 * std::max(1., point.cartesianGradientTrace))
                    return false;
            return true;
        };
        check(model.posteriorPointVariance({}).empty(),
              "An empty cold-model uncertainty query must be empty");
        rejects([&] { model.posteriorPointVariance({qa}); },
                "Cold nonempty uncertainty requires fitting");
        check(model.addObservations(initial, values) == 2,
              "Both initial native sites must enter the archive");
        check(model.posteriorPointVariance({}).empty(),
              "An empty dirty-model uncertainty query must be empty");
        rejects([&] { model.posteriorPointVariance({qa}); },
                "Unfitted native observations cannot supply uncertainty");
        model.refitLocal(initial, values, 3);
        check(model.fittedObservations() == 2,
              "A bounded fit must contain both initial sites");
        check(model.posteriorPointVariance({}).empty(),
              "An empty fitted-model uncertainty query must be empty");
        const auto first = model.posteriorPointVariance({qa, qc});
        check(first.size() == 2,
              "Fitted uncertainty must preserve the query count");
        check(
            finiteVariances(first),
            "Fitted variances must be finite, nonnegative and mass consistent");
        check(model.addObservations({qc}, {native(c)}) == 1 &&
                  model.fittedObservations() == 0,
              "A new native site must invalidate the fitted posterior");
        check(model.posteriorPointVariance({}).empty(),
              "An empty invalidated-model uncertainty query must be empty");
        rejects(
            [&] {
                model.posteriorPointVariance({qa, qc});
            },
            "Appended native data require refitting before uncertainty");
        const std::vector<V> all{qa, qb, qc};
        model.refitArchivedLocal(all, all, 3);
        check(model.fittedObservations() == 3,
              "Archived local refitting must retain all required native sites");
        check(model.posteriorPointVariance({}).empty(),
              "An empty refitted-model uncertainty query must be empty");
        const auto refitted = model.posteriorPointVariance(all);
        check(refitted.size() == 3,
              "Refitted uncertainty must preserve every query");
        check(finiteVariances(refitted),
              "Refitted variances must remain nonnegative and mass consistent");
        std::cout
            << checks
            << " native GP variance fitting and mass-coordinate checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
