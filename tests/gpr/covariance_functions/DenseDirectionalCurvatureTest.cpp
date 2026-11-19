// SPDX-License-Identifier: MIT
// Dense channel-pair curvature against pair tiles on a periodic cutoff-0
// derivative GP: D >= 300, n = 10, every atom moving.
#include <cmath>
#include <iostream>
#include <limits>

#include "tests/support/SyntheticPeriodicDerivative.h"

namespace {

bool agrees(double relative, const char* what, double bound = 1e-10)
{
    const bool ok = std::isfinite(relative) && relative <= bound;
    std::cout << what << " relative " << relative << " bound " << bound
              << (ok ? " ok" : " FAIL") << '\n';
    return ok;
}

gpr::EnergyAndGradient bind(double& energy, Eigen::VectorXd& gradient)
{
    return gpr::EnergyAndGradient(energy, gradient);
}

}  // namespace

int main()
{
    try {
        constexpr Eigen::Index kAtoms = 100;
        constexpr Eigen::Index kConfigurations = 10;
        const auto system =
            gpr::tests::makeSyntheticPeriodicDerivative(kAtoms, kConfigurations);
        if (system.dof < 300 || system.n_conf != 10 ||
            system.configuration.pair_cutoff != 0.0 ||
            system.configuration.atoms_mov.type.size() != kAtoms ||
            system.configuration.atoms_froz_active.type.size() != 0 ||
            system.configuration.cell[0] <= 0.0 ||
            system.x.rows() != kConfigurations * (system.dof + 1)) {
            std::cerr << "synthetic periodic system is not the requested "
                         "layout\n";
            return 1;
        }

        gpr::GaussianProcessRegression dense;
        gpr::GaussianProcessRegression tiles;
        gpr::tests::prepareExactPeriodicModel(dense, system,
                                              /*pair_tiles=*/false,
                                              /*directional_tiles=*/false);
        gpr::tests::prepareExactPeriodicModel(tiles, system,
                                              /*pair_tiles=*/true,
                                              /*directional_tiles=*/true);
        // The helper selects the Cholesky factor. On the Kokkos backend that
        // factor is the resident posterior, whose dense contraction is the
        // wrong algorithm for a 300-degree-of-freedom tile comparison.
        // HS-SVD keeps both assemblies on the host path this test measures.
        dense.setHssvdBackend(true);
        tiles.setHssvdBackend(true);
        const Eigen::VectorXd theta = gpr::tests::syntheticTheta(tiles);
        const Eigen::VectorXd direction =
            Eigen::VectorXd::LinSpaced(theta.size(), -0.35, 0.55);
        if (direction.size() < 2) {
            std::cerr << "theta is shorter than a magnitude and one length\n";
            return 1;
        }

        double dense_energy = 0.0, tile_energy = 0.0;
        Eigen::VectorXd dense_gradient, tile_gradient;
        auto dense_objective = bind(dense_energy, dense_gradient);
        auto tile_objective = bind(tile_energy, tile_gradient);
        dense.evaluateEnergyAndGradient(theta, system.x, system.indices,
                                        system.y, dense_objective);
        tiles.evaluateEnergyAndGradient(theta, system.x, system.indices,
                                        system.y, tile_objective);
        if (!std::isfinite(dense_energy) || !std::isfinite(tile_energy) ||
            dense_gradient.size() != theta.size() ||
            tile_gradient.size() != theta.size()) {
            std::cerr << "NLML energy or gradient was not finite\n";
            return 1;
        }

        double dense_curvature = std::numeric_limits<double>::quiet_NaN();
        double tile_curvature = std::numeric_limits<double>::quiet_NaN();
        dense.pair_local_directional_tiles_for_testing_ = 0;
        tiles.pair_local_directional_tiles_for_testing_ = 0;
        if (!dense.evaluateDirectionalCurvature(system.indices, system.x,
                                                system.y, direction,
                                                dense_curvature) ||
            !tiles.evaluateDirectionalCurvature(system.indices, system.x,
                                                system.y, direction,
                                                tile_curvature)) {
            std::cerr << "directional curvature was refused\n";
            return 1;
        }
        const auto tile_count = tiles.pair_local_directional_tiles_for_testing_;
        const auto expected_tiles = static_cast<std::size_t>(
            kConfigurations * (kConfigurations + 1) / 2);
        std::cout << "D=" << system.dof << " n=" << system.n_conf
                  << " rows=" << system.x.rows()
                  << " cutoff=" << system.configuration.pair_cutoff
                  << " dense_tiles="
                  << dense.pair_local_directional_tiles_for_testing_
                  << " tile_tiles=" << tile_count << '\n';
        if (dense.pair_local_directional_tiles_for_testing_ != 0 ||
            tile_count != expected_tiles) {
            std::cerr << "tile ownership did not match the two paths\n";
            return 1;
        }

        const double gradient_gap =
            gpr::tests::relativeMaxAbs(tile_gradient, dense_gradient);
        const double curvature_gap =
            gpr::tests::relativeMaxAbs(tile_curvature, dense_curvature);
        // The two assemblies sum the same pair terms of a covariance entry
        // in different orders, so an entry differs by the rounding of that
        // sum: sqrt(pairs) units in the last place of the kernel magnitude.
        // The curvature contracts those entries with the inverse covariance,
        // whose scale is one over the noise variance. That product is the
        // resolution of the comparison; the bound is no tighter.
        const double pair_terms =
            0.5 * static_cast<double>(kAtoms) * static_cast<double>(kAtoms - 1);
        const double curvature_bound =
            std::sqrt(pair_terms) * std::numeric_limits<double>::epsilon() *
            tiles.getSexpAtCovarianceFunction().getMagnSigma2() /
            tiles.getLikGaussian().getSigma2();
        const bool ok =
            agrees(gradient_gap, "NLML gradient") &&
            agrees(curvature_gap, "directional curvature", curvature_bound);
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
