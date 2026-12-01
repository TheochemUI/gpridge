// SPDX-License-Identifier: MIT
// Build against an installed library:
//   flags=$(pkg-config --cflags --libs gpridge)
//   c++ -std=c++20 -o band_examples band_examples.cpp $flags
#include <algorithm>
#include <array>
#include <gpr/capi/gpridge.hpp>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace gpr::capi;

void bowl(int n, const double* x, double* energy, double* gradient, void*)
{
    *energy = 0.0;
    for (int i = 0; i < n; ++i) {
        *energy += 0.5 * x[i] * x[i];
        gradient[i] = x[i];
    }
}

NebResult standardBand()
{
    const std::array reactant{-0.558224, 1.441726};
    const std::array product{0.623499, 0.028038};
    auto config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_STANDARD;
    config.verbose = 0;
    config.max_outer_iter = 400;
    config.conv_tol = 0.5;
    return neb_search(gpr_oracle_muller_brown, nullptr, reactant.data(),
                      product.data(), 2, 7, config);
}

NebResult localBand()
{
    const std::array reactant{0.4, 0.0, 0.0};
    const std::array product{-0.2, 0.0, 0.0};
    auto config = gpr_neb_config_defaults();
    config.verbose = 0;
    config.max_outer_iter = 2;
    config.conv_tol = 1.0;
    auto local = gpr_local_band_config_defaults();
    local.initial_sweep = 0;
    local.inner_max = 1;
    local.refit_iters = 0;
    return neb_search_local(bowl, nullptr, nullptr, nullptr, reactant.data(),
                            product.data(), 3, 1, &config, &local);
}

NebResult periodicBand()
{
    const std::array reactant{0.4, 0.0, 0.0, 0.2, 0.0, 0.0};
    const std::array product{-0.3, 0.0, 0.0, 0.2, 0.0, 0.0};
    const std::array cell{8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
    const std::array frozen{0, 1};
    const std::array numbers{1, 1};
    auto descriptor = gpr_atoms_config_defaults();
    descriptor.n_atoms_total = 2;
    descriptor.is_frozen = frozen.data();
    descriptor.atomic_nrs = numbers.data();
    const auto atoms = Atoms::create(descriptor);
    auto config = gpr_periodic_band_config_defaults();
    config.verbose = 0;
    config.fmax = 0.05;
    config.steps = 40;
    config.convergence_norm = GPR_NORM_L2;
    auto band =
        neb_search_periodic(bowl, nullptr, &atoms, cell.data(), reactant.data(),
                            product.data(), 6, 3, &config);
    for (int i = 0; i < band.n_images(); ++i) {
        const auto x = band.image_positions(i, 6);
        if (!std::equal(x.begin() + 3, x.end(), reactant.begin() + 3))
            throw std::runtime_error("frozen atom moved");
    }
    return band;
}

NebResult runBand(std::string_view mode)
{
    if (mode == "standard") return standardBand();
    if (mode == "local") return localBand();
    if (mode == "periodic") return periodicBand();
    throw std::runtime_error("choose standard, local or periodic");
}
}  // namespace

int main(int argc, char** argv)
try {
    if (GPR_ABI_CHECK() != GPR_SUCCESS)
        throw std::runtime_error(gpr_last_error_message());
    if (argc != 2)
        throw std::runtime_error("choose standard, local or periodic");
    const auto band = runBand(argv[1]);
    for (int i = 0; i < band.n_images(); ++i)
        std::cout << "image " << i << "  E = " << std::fixed
                  << std::setprecision(4) << band.image_energy(i) << '\n';
    std::cout << "converged " << band.converged() << " oracle "
              << band.oracle_calls() << " certificate "
              << band.report().n_certificate_calls << " barrier "
              << band.barrier() << '\n';
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
