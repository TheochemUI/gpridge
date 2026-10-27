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
                throw std::runtime_error("GP returned-batch check " +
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
        for (bool periodic: {false, true}) {
            gpr::AtomsConfiguration config;
            config.atoms_mov.type.resize(1, 1);
            config.atoms_mov.type.setZero();
            config.atoms_froz_active.positions = Eigen::MatrixXd::Zero(1, 3);
            config.atoms_froz_active.type.resize(1, 1);
            config.atoms_froz_active.type.setConstant(1);
            config.pairtype.resize(2, 2);
            config.pairtype << -1, 0, 0, -1;
            config.n_pt = 1;
            if (periodic) {
                config.cell[0] = 10;
                config.cell[3] = 8;
                config.cell[4] = 3;
                config.cell[8] = 9;
            }
            MassMetric metric(V::Constant(3, 2), V::Zero(3));
            gpr::InputParameters p;
            p.max_iter.value = 100;
            p.report_level.value = 0;
            p.optimization_alg.value = "SCG_opt";
            p.jitter_sigma2.value = 1e-12;
            p.sigma2.value = 1e-12;
            LineIntegralGPModel model(p, config, metric),
                direct(p, config, metric);
            V a(3), b(3), c(3);
            a << 1.1, .2, .3;
            b << 1.3, .4, .5;
            c << 1.2, .35, .6;
            auto value = [&](const V& x) {
                return PotentialEvaluation{
                    1 / x.norm(),
                    metric.gradient(V(-x / std::pow(x.norm(), 3)))};
            };
            auto native = [&](const std::vector<V>& q) {
                std::vector<PotentialEvaluation> out;
                for (const auto& point: q)
                    out.push_back(value(metric.physical(point)));
                return out;
            };
            const std::vector<V> qa{metric.weighted(a)}, qb{metric.weighted(b)};
            const auto va = model.observeNativeBatch(qa, native);
            check(model.observations() == 1);
            check(va[0].energy == value(a).energy);
            model.refit({}, {});
            direct.refit(qa, va);
            check(bool(model.prepareHessian(qa[0])));
            const auto vb = model.observeNativeBatch(qb, native);
            check(model.observations() == 2);
            check(model.hasObservation(qb[0]));
            check((vb[0].gradient - value(b).gradient).norm() < 1e-14);
            reject([&] { model.evaluate(qa); });
            check(!model.prepareHessian(qa[0]));
            reject([&] {
                model.observeNativeBatch(
                    {metric.weighted(c)},
                    [](const auto&) -> std::vector<PotentialEvaluation> {
                        throw std::domain_error(
                            "Electronic batch has no closed return");
                    });
            });
            check(model.observations() == 2);
            check(!model.hasObservation(metric.weighted(c)));
            reject([&] {
                model.observeNativeBatch({metric.weighted(c)}, [](const auto&) {
                    return std::vector<PotentialEvaluation>{};
                });
            });
            check(model.observations() == 2);
            reject([&] { model.observeNativeBatch(qa, {}); });
            model.refit({}, {});
            direct.refit(qb, vb);
            const auto prediction =
                           model.evaluate({metric.weighted(c)}).front(),
                       reference =
                           direct.evaluate({metric.weighted(c)}).front();
            check(std::abs(prediction.energy - reference.energy) < 1e-12);
            check((prediction.gradient - reference.gradient).norm() < 1e-12);
            check(model.observeNativeBatch(qb, native).size() == 1);
            check(model.observations() == 2);
            if (periodic) {
                V shifted = b;
                shifted[0] += 26;
                shifted[1] += 6;
                model.observeNativeBatch({metric.weighted(shifted)},
                                         [&](const auto&) { return vb; });
                check(model.observations() == 2);
            }
            check(bool(model.prepareHessian(qa[0])));
        }
        std::cout
            << checks
            << " closed-return ownership, rejected-path learning, failed-batch "
               "isolation and periodic duplicate checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
