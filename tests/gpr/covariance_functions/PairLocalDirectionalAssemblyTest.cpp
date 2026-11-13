// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/ml/GaussianProcessRegression.h"
using V = Eigen::VectorXd;
using M = gpr::EigenMatrix;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool ok) {
            ++checks;
            if (!ok)
                throw std::runtime_error("Directional assembly check " +
                                         std::to_string(checks));
        };
        for (bool periodic: {false, true})
            for (double cutoff: {0., 2.8})
                for (bool noise: {false, true}) {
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
                    gpr::GaussianProcessRegression model;
                    gpr::InputParameters input;
                    model.initialize(input, configuration);
                    model.setPairLocalTiles(true);
                    model.getSexpAtCovarianceFunction().setMagnSigma2(.7);
                    model.getSexpAtCovarianceFunction()
                        .getLengthScaleRef()
                        .resize(1, 3);
                    model.getSexpAtCovarianceFunction().getLengthScaleRef()
                        << .8,
                        1.1, 1.4;
                    model.getLikGaussian().setSigma2(1e-5);
                    M positions(2, 6);
                    positions << .2, .3, .1, 1.4, -.2, .7, .3, .4, .15, 1.5,
                        -.1, .8;
                    M x(14, 6);
                    V indices(14);
                    for (Eigen::Index channel = 0; channel < 7; ++channel) {
                        x.middleRows(2 * channel, 2) = positions;
                        indices.segment(2 * channel, 2).setConstant(channel);
                    }
                    gpr::TrainingKernelGeometry geometry;
                    check(model.prepareTrainingKernelGeometry(x, indices,
                                                              geometry));
                    check(geometry.pair_local.valid);
                    const V dimensions = V::LinSpaced(6, 1., 6.);
                    const auto parameters =
                        model.getSexpAtCovarianceFunction().combineParameters();
                    const V direction = V::LinSpaced(
                        parameters.size() + (noise ? 1 : 0), -.7, .45);
                    M directFirst, directSecond, first, second;
                    // The default is the pair tiles. The reference is the
                    // channel-pair assembly, including cutoff 0.
                    model.setPairLocalDirectionalTiles(false);
                    check(
                        model
                            .assembleDirectionalCovarianceDerivativesFromGeometry(
                                geometry, x, indices, dimensions, direction,
                                directFirst, directSecond, true));
                    model.setPairLocalDirectionalTiles(true);
                    model.pair_local_directional_tiles_for_testing_ = 0;
                    check(
                        model
                            .assembleDirectionalCovarianceDerivativesFromGeometry(
                                geometry, x, indices, dimensions, direction,
                                first, second, true));
                    check(model.pair_local_directional_tiles_for_testing_ == 3);
                    auto close = [&](const M& actual, const M& expected) {
                        check(actual.allFinite() && expected.allFinite() &&
                              (actual - expected).cwiseAbs().maxCoeff() <=
                                  1e-10 *
                                      std::max(1.,
                                               expected.cwiseAbs().maxCoeff()));
                    };
                    close(first, directFirst);
                    close(second, directSecond);
                    geometry.blocks.front().geometry.valid = false;
                    check(
                        !model
                             .assembleDirectionalCovarianceDerivativesFromGeometry(
                                 geometry, x, indices, dimensions, direction,
                                 first, second, true));
                    check(first.size() == 0 && second.size() == 0);
                }
        std::cout
            << checks
            << " directional assembly checks pass for physical channel order, "
               "periodic cells, likelihood noise and invalid geometry\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
