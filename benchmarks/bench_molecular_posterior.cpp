// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <Kokkos_Core.hpp>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

#include "gpr/linalg/KokkosMolecularPosterior.h"
#include "structures/Structures.h"

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "Usage: bench_molecular_posterior ATOMS GEOMETRIES\n";
        return 2;
    }
    const int atoms = std::atoi(argv[1]), geometries = std::atoi(argv[2]);
    if (atoms < 2 || atoms > 128 || geometries < 2 || geometries > 512)
        return 2;
    Kokkos::ScopeGuard runtime(argc, argv);
    const int dimensions = 3 * atoms, order = geometries * (dimensions + 1);
    gpr::AtomsConfiguration conf;
    conf.n_pt = 1;
    conf.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    conf.atoms_mov.type = gpr::FieldMatrixIdx::Zero(1, atoms);
    conf.atoms_mov.positions = gpr::Coord::Zero(1, dimensions);
    conf.atoms_froz_active.type.resize(1, 0);
    conf.atoms_froz_active.positions.resize(1, 0);
    gpr::EigenMatrix rows(order, dimensions);
    Eigen::VectorXd channels(order), targets(order);
    for (int c = 0; c <= dimensions; ++c)
        for (int g = 0; g < geometries; ++g) {
            const int row = c * geometries + g;
            channels(row) = c;
            targets(row) = .05 * std::sin(.2 * (g + 1) + .1 * c);
            for (int a = 0; a < atoms; ++a) {
                rows(row, 3 * a) = 1.3 * a + .05 * std::sin(.1 * g + a);
                rows(row, 3 * a + 1) =
                    .3 * std::cos(.4 * a) + .03 * std::cos(.2 * g + a);
                rows(row, 3 * a + 2) =
                    .2 * std::sin(.8 * a) + .02 * std::sin(.3 * g + a);
            }
        }
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(order, 1e-4);
    const Eigen::VectorXd lengths = Eigen::VectorXd::Constant(1, .5);
    gpr::linalg::KokkosMolecularPosterior model(conf);
    auto seconds = [](const auto& begin) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             begin)
            .count();
    };
    Eigen::VectorXd mean, variance;
    double nll = 0, fit = 0, gradient_time = 0, prediction = 0,
           gradient_norm = 0;
    for (int repeat = 0; repeat < 3; ++repeat) {
        auto begin = std::chrono::steady_clock::now();
        nll = model.condition(rows, channels, targets, noise, lengths,
                              1.0 + .05 * repeat, .2, 1e-10, 1e-10);
        fit += seconds(begin);
        if (!std::isfinite(nll)) return 1;
        begin = std::chrono::steady_clock::now();
        gradient_norm = model.gradient().norm();
        gradient_time += seconds(begin);
        begin = std::chrono::steady_clock::now();
        model.predict(rows.topRows(geometries), channels.head(geometries),
                      &mean, &variance);
        prediction += seconds(begin);
        if (!mean.allFinite() || !variance.allFinite() ||
            !std::isfinite(gradient_norm))
            return 1;
    }
    const auto stats = model.stats();
    std::cout << std::setprecision(17) << "{\"execution\":\""
              << Kokkos::DefaultExecutionSpace::name()
              << "\",\"atoms\":" << atoms << ",\"geometries\":" << geometries
              << ",\"order\":" << order << ",\"repeats\":3"
              << ",\"fit_seconds\":" << fit / 3
              << ",\"gradient_seconds\":" << gradient_time / 3
              << ",\"prediction_seconds\":" << prediction / 3
              << ",\"nll\":" << nll << ",\"gradient_norm\":" << gradient_norm
              << ",\"mean_norm\":" << mean.norm()
              << ",\"variance_norm\":" << variance.norm()
              << ",\"input_bytes\":" << stats.input_bytes
              << ",\"output_bytes\":" << stats.output_bytes
              << ",\"descriptor_builds\":" << stats.descriptor_builds
              << ",\"descriptor_entries\":" << stats.descriptor_entries
              << "}\n";
}
