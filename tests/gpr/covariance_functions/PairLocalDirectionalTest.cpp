// SPDX-License-Identifier: MIT
#include <iostream>
#include <limits>
#include <stdexcept>

#include "gpr/ml/gp/PairLocalKernel.h"
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
namespace pl = gpr::pairlocal;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Pair directional check " +
                                         std::to_string(checks));
        };
        auto close = [&](const M& a, const M& b, double tolerance) {
            check(a.rows() == b.rows() && a.cols() == b.cols() &&
                  a.allFinite() && b.allFinite() &&
                  (a - b).cwiseAbs().maxCoeff() <=
                      tolerance * std::max(1., b.cwiseAbs().maxCoeff()));
        };
        for (bool periodic: {false, true})
            for (double cutoff: {0., 2.8})
                for (int mode: {0, 1, 2, 3}) {
                    gpr::AtomsConfiguration configuration;
                    configuration.pair_cutoff = cutoff;
                    configuration.pair_cutoff_width = cutoff > 0. ? 1. : 0.;
                    configuration.atoms_mov.type.resize(1, 2);
                    configuration.atoms_mov.type << 0, 1;
                    configuration.atoms_froz_active.type.resize(1, 2);
                    configuration.atoms_froz_active.type << 2, 2;
                    configuration.atoms_froz_active.positions.resize(1, 6);
                    configuration.atoms_froz_active.positions << -1.2, .6, .4,
                        2.6, -.7, .5;
                    configuration.pairtype.resize(3, 3);
                    configuration.pairtype << -1, 0, 1, 0, -1, 2, 1, 2, -1;
                    configuration.n_pt = 3;
                    if (periodic) {
                        configuration.cell[0] = 8.;
                        configuration.cell[3] = 3.;
                        configuration.cell[4] = 7.;
                        configuration.cell[8] = 9.;
                    }
                    M positions(2, 6);
                    positions << .2, .3, .1, 1.4, -.2, .7, .3, .4, .15, 1.5,
                        -.1, .8;
                    pl::Geometry geometry;
                    check(
                        pl::buildGeometry(configuration, positions, geometry));
                    V theta(mode == 1 ? 2 : 4);
                    theta(0) = .3;
                    if (mode == 1)
                        theta(1) = -.2;
                    else
                        theta.tail(3) << -.2, .1, .4;
                    if (mode == 3)
                        theta(2) = std::numeric_limits<double>::infinity();
                    const std::vector<Eigen::Index> groups =
                        mode == 2 ? std::vector<Eigen::Index>{0, 1, 0}
                                  : std::vector<Eigen::Index>{};
                    const auto weights = pl::weightsFromLogParameters(theta, 3);
                    check(weights.valid);
                    pl::TileEvaluator evaluator(geometry, weights, groups);
                    V direction =
                        V::LinSpaced(evaluator.parameterCount(), -.7, .45);
                    auto shifted = [&](double h) {
                        V result = theta;
                        result(0) += h * direction(0);
                        for (Eigen::Index t = 0; t < (mode == 1 ? 1 : 3); ++t) {
                            const auto group = groups.empty() ? t : groups[t];
                            result(1 + t) += h * direction(1 + group);
                        }
                        return result;
                    };
                    constexpr double step = 2e-5;
                    const auto plusWeights =
                        pl::weightsFromLogParameters(shifted(step), 3);
                    const auto minusWeights =
                        pl::weightsFromLogParameters(shifted(-step), 3);
                    pl::TileEvaluator plus(geometry, plusWeights, groups),
                        minus(geometry, minusWeights, groups);
                    auto firstReference = [&](pl::TileEvaluator& eval) {
                        M total = M::Zero(7, 7), part;
                        for (Eigen::Index p = 0; p < direction.size(); ++p) {
                            eval.tile(p, part);
                            total += direction(p) * part;
                        }
                        return total;
                    };
                    for (Eigen::Index i = 0; i < 2; ++i)
                        for (Eigen::Index j = 0; j < 2; ++j) {
                            evaluator.prepare(i, j);
                            plus.prepare(i, j);
                            minus.prepare(i, j);
                            M first, second;
                            evaluator.directional(direction, first, second);
                            close(first, firstReference(evaluator), 2e-13);
                            const M finiteDifference =
                                (firstReference(plus) - firstReference(minus)) /
                                (2 * step);
                            close(second, finiteDifference, 2e-7);
                            evaluator.prepare(j, i);
                            M reverseFirst, reverseSecond;
                            evaluator.directional(direction, reverseFirst,
                                                  reverseSecond);
                            close(first, reverseFirst.transpose(), 2e-13);
                            close(second, reverseSecond.transpose(), 2e-13);
                            evaluator.prepare(i, j);
                            V amplitude = V::Zero(direction.size());
                            amplitude(0) = 1;
                            M value;
                            evaluator.tile(0, value);
                            evaluator.directional(amplitude, first, second);
                            close(first, value, 2e-13);
                            close(second, value, 2e-13);
                        }
                    bool refused = false;
                    try {
                        M first, second;
                        evaluator.directional(V::Zero(direction.size() + 1),
                                              first, second);
                    } catch (const std::invalid_argument&) {
                        refused = true;
                    }
                    check(refused);
                    pl::TileEvaluator unprepared(geometry, weights, groups);
                    refused = false;
                    try {
                        M first, second;
                        unprepared.directional(direction, first, second);
                    } catch (const std::invalid_argument&) {
                        refused = true;
                    }
                    check(refused);
                }
        std::cout
            << checks
            << " pair-local directional checks pass across shared, distinct, "
               "tied and zero weights, periodic cells and cross tiles\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
