// SPDX-License-Identifier: MIT
#include <iostream>
#include <limits>

#include "gpr/quantum/GPLineIntegralNEB.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        int checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Mass GP Hessian check " +
                                         std::to_string(checks));
        };
        for (bool periodic: {false, true}) {
            gpr::AtomsConfiguration configuration;
            configuration.atoms_mov.type.resize(1, 2);
            configuration.atoms_mov.type.setZero();
            configuration.atoms_froz_active.positions.resize(1, 6);
            configuration.atoms_froz_active.positions << -3., 0., 0., 3., 0.,
                0.;
            configuration.atoms_froz_active.type.resize(1, 2);
            configuration.atoms_froz_active.type.setConstant(1);
            configuration.pairtype.resize(2, 2);
            configuration.pairtype << 0, 1, 1, -1;
            configuration.n_pt = 2;
            if (periodic) {
                configuration.cell[0] = 10.;
                configuration.cell[3] = 2.;
                configuration.cell[4] = 8.;
                configuration.cell[6] = 1.;
                configuration.cell[7] = 1.;
                configuration.cell[8] = 9.;
            }
            const gpr::geometry::PairBox box(configuration.cell);
            V masses(6), center(6);
            masses << 2., 2., 2., 5., 5., 5.;
            center << .2, .3, .4, -.1, .1, .2;
            MassMetric metric(masses, center);
            auto native = [&](const V& x) {
                double energy = 0;
                V gradient = V::Zero(6);
                for (int a = 0; a < 2; ++a) {
                    for (int b = a + 1; b < 2; ++b) {
                        const Eigen::Vector3d delta =
                            box.displacement(x.segment<3>(b), x.segment<3>(a));
                        const double r = delta.norm();
                        energy += 1 / r;
                        gradient.segment<3>(a) -= delta / (r * r * r);
                        gradient.segment<3>(b) += delta / (r * r * r);
                    }
                    for (double fixed: {-3., 3.}) {
                        const Eigen::Vector3d point(fixed, 0., 0.);
                        const Eigen::Vector3d delta =
                            box.displacement(point, x.segment<3>(a));
                        const double r = delta.norm();
                        energy += 1 / r;
                        gradient.segment<3>(a) -= delta / (r * r * r);
                    }
                }
                return PotentialEvaluation{energy, metric.gradient(gradient)};
            };
            V base(6);
            base << -.6, .25, .3, 1.1, .55, -.2;
            std::vector<V> points;
            std::vector<PotentialEvaluation> measured;
            for (int j = 0; j < 5; ++j) {
                V x = base;
                x[0] += .03 * (j - 2);
                x[2] += .007 * j;
                x[3] -= .02 * j;
                x[4] += .009 * j;
                points.push_back(metric.weighted(x));
                measured.push_back(native(x));
            }
            gpr::InputParameters parameters;
            parameters.jitter_sigma2.value = 1e-12;
            parameters.sigma2.value = 1e-12;
            parameters.magnSigma2.value = 1.;
            parameters.max_iter.value = 100;
            parameters.report_level.value = 0;
            parameters.optimization_alg.value = "SCG_opt";
            LineIntegralGPModel model(parameters, configuration, metric);
            model.refit(points, measured);
            V x = base;
            x[0] += .013;
            x[1] += .007;
            x[2] -= .011;
            x[3] += .009;
            x[4] -= .008;
            x[5] += .006;
            const V q = metric.weighted(x);
            const auto hessian = model.prepareHessian(q);
            check(bool(hessian));
            M matrix(6, 6);
            double largestError = 0;
            for (int column = 0; column < 6; ++column) {
                V direction = V::Zero(6);
                direction[column] = 1.;
                V action;
                check(hessian(direction, action));
                check(action.size() == 6 && action.allFinite());
                matrix.col(column) = action;
                const double step = 2e-5;
                const auto plus =
                    model.evaluate({V(q + step * direction)}).front();
                const auto minus =
                    model.evaluate({V(q - step * direction)}).front();
                const V expected =
                    (plus.gradient - minus.gradient) / (2 * step);
                largestError =
                    std::max(largestError, (action - expected).norm());
                check((action - expected).norm() <
                      2e-6 * std::max(1., expected.norm()));
            }
            check(matrix.norm() > 1e-5);
            check((matrix - matrix.transpose()).norm() <
                  5e-6 * std::max(1., matrix.norm()));
            const V direction = V::LinSpaced(6, .2, 1.3);
            V first, doubled, zero;
            check(hessian(direction, first));
            check(hessian(2 * direction, doubled));
            check((doubled - 2 * first).norm() <
                  1e-10 * std::max(1., first.norm()));
            check(hessian(V::Zero(6), zero));
            check(zero.norm() < 1e-12);
            check(!hessian(V::Zero(5), zero));
            V invalid = direction;
            invalid[0] = std::numeric_limits<double>::quiet_NaN();
            check(!hessian(invalid, zero));
            if (periodic) {
                V translated = x;
                translated[0] += 18.;
                translated[1] -= 8.;
                const auto equivalent =
                    model.prepareHessian(metric.weighted(translated));
                V image;
                check(bool(equivalent));
                check(equivalent(direction, image));
                check((image - first).norm() <
                      2e-6 * std::max(1., first.norm()));
            }
            std::cout << "periodic=" << periodic
                      << " maximum_derivative_error=" << largestError
                      << " Hessian_norm=" << matrix.norm() << '\n';
        }
        std::cout << checks
                  << " posterior curvature, unequal masses, linearity and "
                     "periodic image checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
