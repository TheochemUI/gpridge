// SPDX-License-Identifier: MIT
#include <array>
#include <cmath>
#include <fstream>
#include <gpr/capi/gpridge.hpp>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
constexpr int atoms = 5;
constexpr int coords = 3 * atoms;
using Positions = std::array<double, coords>;

void lj(long n, const double* x, const int*, double* forces, double* energy,
        double* noise, const double*, void*)
{
    if (noise) *noise = 0.0;
    if (gpr_potential_lj(x, static_cast<int>(n), 1.0, 1.0, energy, forces) !=
        GPR_SUCCESS) {
        *energy = NAN;
        return;
    }
    for (long i = 0; i < 3 * n; ++i)
        forces[i] = -forces[i];
}

int run(const gpr::capi::Potential& potential, const Positions& reactant,
        const Positions& product, gpr_neb_mode_t mode, int iterations,
        const std::string& name)
{
    const std::array<int, atoms> numbers{10, 10, 10, 10, 10};
    const std::array<double, 9> cell{};
    auto config = gpr_neb_config_defaults();
    config.mode = mode;
    config.conv_tol = 0.05;
    config.max_outer_iter = iterations;
    config.verbose = 0;
    const auto band = gpr::capi::neb_search_potential(
        potential, numbers.data(), cell.data(), reactant.data(), product.data(),
        coords, 7, config);
    const auto energies = band.all_energies();
    if (!band.converged() || energies.size() != 9)
        throw std::runtime_error(name + " band did not converge");
    const double barrier =
        energies.at(band.max_energy_image()) - energies.front();
    if (std::abs(barrier - 0.6232) > 0.001)
        throw std::runtime_error(name + " barrier outside tolerance");
    std::ofstream output(name + ".dat");
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << std::setprecision(17);
    for (int i = 0; i < band.n_images(); ++i) {
        output << energies[i];
        for (double x: band.image_positions(i, coords))
            output << ' ' << x;
        output << '\n';
    }
    output.close();
    std::cout << name << ": barrier " << std::fixed << std::setprecision(4)
              << barrier << " eV, " << band.oracle_calls() << " oracle calls\n";
    return band.oracle_calls();
}
}  // namespace

int main()
try {
    std::array<Positions, 2> endpoints{};
    for (auto& endpoint: endpoints)
        for (double& x: endpoint)
            if (!(std::cin >> x)) throw std::runtime_error("invalid endpoints");
    if (GPR_ABI_CHECK() != GPR_SUCCESS)
        throw std::runtime_error(gpr_last_error_message());
    const auto potential = gpr::capi::Potential::from_force(lj);
    const int standard = run(potential, endpoints[0], endpoints[1],
                             GPR_NEB_STANDARD, 2000, "standard");
    const int gp =
        run(potential, endpoints[0], endpoints[1], GPR_NEB_GP_OIE, 200, "gp");
    return gp < standard ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
