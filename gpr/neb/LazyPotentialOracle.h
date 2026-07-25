// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_LAZYPOTENTIALORACLE_H_
#define GPR_NEB_LAZYPOTENTIALORACLE_H_

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "GPNEB.h"
#include "gpr/potentials/PotentialWrapper.h"

namespace gpr {
namespace neb {
namespace detail {

struct LazyPotentialOracleState {
    explicit LazyPotentialOracleState(
        std::function<pot::PotentialWrapper()> factory_in)
        : factory(std::move(factory_in))
    {
        if (!factory) {
            throw std::invalid_argument(
                "lazy potential oracle requires a potential factory");
        }
    }

    std::function<pot::PotentialWrapper()> factory;
    std::unique_ptr<pot::PotentialWrapper> potential;
    std::vector<double> energy_noise_samples;
    std::vector<double> force_noise_samples;
};

inline void updateMedianNoiseSample(std::vector<double>& samples,
                                    double sample, double* median_out)
{
    if (!median_out || !std::isfinite(sample) || sample <= 0.0) return;
    samples.push_back(sample);
    std::vector<double> sorted(samples);
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2,
                     sorted.end());
    double median = sorted[sorted.size() / 2];
    if (sorted.size() % 2 == 0) {
        const double lo =
            *std::max_element(sorted.begin(),
                              sorted.begin() + sorted.size() / 2);
        median = 0.5 * (lo + median);
    }
    *median_out = median;
}

}  // namespace detail

inline NEBOracle makeLazyPotentialOracle(
    std::function<pot::PotentialWrapper()> potential_factory,
    std::vector<int> atomic_numbers, std::array<double, 9> box,
    int& oracle_call_counter, double* oracle_seconds = nullptr,
    double* oracle_energy_noise_rms = nullptr,
    const bool* oracle_variance_updates_enabled = nullptr,
    double* oracle_force_noise_rms = nullptr)
{
    auto state = std::make_shared<detail::LazyPotentialOracleState>(
        std::move(potential_factory));
    return [state, atomic_numbers = std::move(atomic_numbers), box,
            &oracle_call_counter, oracle_seconds, oracle_energy_noise_rms,
            oracle_variance_updates_enabled, oracle_force_noise_rms](
            const Eigen::VectorXd& positions) -> std::pair<double, Eigen::VectorXd> {
        const long n_atoms = static_cast<long>(atomic_numbers.size());
        if (positions.size() != 3 * n_atoms) {
            throw std::runtime_error(
                "oracle: positions size mismatch with atom count");
        }

        if (!state->potential) {
            state->potential =
                std::make_unique<pot::PotentialWrapper>(state->factory());
        }

        Eigen::VectorXd forces = Eigen::VectorXd::Zero(positions.size());
        double energy = 0.0;
        double energy_noise_rms = 0.0;
        double force_noise_rms = 0.0;
        const auto oracle_t0 = std::chrono::steady_clock::now();
        state->potential->forceWithUncertainty(
            n_atoms, positions.data(), atomic_numbers.data(), forces.data(),
            &energy, &energy_noise_rms, &force_noise_rms, box.data());
        if (oracle_seconds) {
            *oracle_seconds += std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - oracle_t0)
                                   .count();
        }
        ++oracle_call_counter;
        const bool record_variance = !oracle_variance_updates_enabled ||
                                     *oracle_variance_updates_enabled;
        if (record_variance) {
            // Median, not mean: the model-noise floor should describe the
            // majority region the surrogate actually works in. A minority
            // of wall-region calls carries eV-scale model uncertainty
            // (repulsive geometries on the initial interpolated band), and
            // a running mean lets that heavy tail set the floor for the
            // whole run -- the saddle-region data, where the model is
            // confident to ~1e-3 eV, then swims in a fake noise bath and
            // the likelihood smooths the fit flat.
            detail::updateMedianNoiseSample(state->energy_noise_samples,
                                            energy_noise_rms,
                                            oracle_energy_noise_rms);
            detail::updateMedianNoiseSample(state->force_noise_samples,
                                            force_noise_rms,
                                            oracle_force_noise_rms);
        }
        return {energy, -forces};
    };
}

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_LAZYPOTENTIALORACLE_H_
