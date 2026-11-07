// SPDX-License-Identifier: MIT
// One exact-NLML directional curvature probe at n=10, D=762.
// The old path rebuilds channel-pair blocks. The new path uses pair tiles.
#include <chrono>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "gpr/linalg/LinalgThreads.h"
#include "tests/support/SyntheticPeriodicDerivative.h"

namespace {

struct Probe {
    int threads = 1;
    const char* path = "";
    int repeat = 0;
    double seconds = 0.0;
    double curvature = 0.0;
    std::size_t tiles = 0;
    std::size_t geometry_builds = 0;
};

Probe timeProbe(const gpr::tests::SyntheticPeriodicDerivative& system,
                bool tiles, int threads, int repeat)
{
    gpr::linalg::configureLinalgThreads(threads);
    gpr::GaussianProcessRegression model;
    gpr::tests::prepareExactPeriodicModel(model, system,
                                          /*pair_tiles=*/true, tiles);
    const Eigen::VectorXd theta = gpr::tests::syntheticTheta(model);
    const Eigen::VectorXd direction =
        Eigen::VectorXd::LinSpaced(theta.size(), -0.35, 0.55);
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient objective(energy, gradient);
    model.evaluateEnergyAndGradient(theta, system.x, system.indices, system.y,
                                    objective);
    const std::size_t builds_before = model.fitGeometryBuildsForTesting();
    model.pair_local_directional_tiles_for_testing_ = 0;
    double curvature = std::numeric_limits<double>::quiet_NaN();
    const auto start = std::chrono::steady_clock::now();
    const bool ok = model.evaluateDirectionalCurvature(
        system.indices, system.x, system.y, direction, curvature);
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - start)
                               .count();
    if (!ok || !std::isfinite(curvature))
        throw std::runtime_error(std::string(tiles ? "tile" : "old") +
                                 " curvature probe failed");
    Probe probe;
    probe.threads = threads;
    probe.path = tiles ? "tile" : "channel-blocks";
    probe.repeat = repeat;
    probe.seconds = seconds;
    probe.curvature = curvature;
    probe.tiles = model.pair_local_directional_tiles_for_testing_;
    probe.geometry_builds =
        model.fitGeometryBuildsForTesting() - builds_before;
    return probe;
}

}  // namespace

int main()
{
    try {
        constexpr Eigen::Index kAtoms = 254;
        constexpr Eigen::Index kConfigurations = 10;
        const auto system =
            gpr::tests::makeSyntheticPeriodicDerivative(kAtoms, kConfigurations);
        std::cout << "layout atoms=" << system.n_atoms
                  << " D=" << system.dof << " n=" << system.n_conf
                  << " rows=" << system.x.rows()
                  << " cutoff=" << system.configuration.pair_cutoff
                  << " frozen="
                  << system.configuration.atoms_froz_active.type.size()
                  << " moving=" << system.configuration.atoms_mov.type.size()
                  << " configured_threads_at_start="
                  << gpr::linalg::configuredLinalgThreads() << '\n';
        std::cout << std::flush;
        std::vector<Probe> probes;
        for (const int threads: {1, 2, 4, 8}) {
            for (const bool tiles: {false, true}) {
                for (int repeat = 1; repeat <= 3; ++repeat) {
                    const Probe probe =
                        timeProbe(system, tiles, threads, repeat);
                    probes.push_back(probe);
                    std::cout << "probe threads=" << probe.threads
                              << " path=" << probe.path
                              << " repeat=" << probe.repeat
                              << " seconds=" << probe.seconds
                              << " curvature=" << probe.curvature
                              << " tiles=" << probe.tiles
                              << " geometry_builds=" << probe.geometry_builds
                              << '\n'
                              << std::flush;
                }
            }
        }
        const double reference = probes.front().curvature;
        double worst = 0.0;
        for (const Probe& probe: probes) {
            const double gap =
                gpr::tests::relativeMaxAbs(probe.curvature, reference);
            if (gap > worst) worst = gap;
            std::cout << "parity threads=" << probe.threads
                      << " path=" << probe.path << " repeat=" << probe.repeat
                      << " relative=" << gap << '\n';
        }
        std::cout << "max_relative=" << worst << '\n';
        return worst <= 1e-10 ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
