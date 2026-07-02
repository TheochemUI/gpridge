// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_LAZYPOTENTIALORACLE_H_
#define GPR_NEB_LAZYPOTENTIALORACLE_H_

#include <Eigen/Dense>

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
    long variance_samples = 0;
};

}  // namespace detail

inline NEBOracle makeLazyPotentialOracle(
    std::function<pot::PotentialWrapper()> potential_factory,
    std::vector<int> atomic_numbers, std::array<double, 9> box,
    int& oracle_call_counter, double* oracle_seconds = nullptr,
    double* oracle_variance_mean = nullptr,
    const bool* oracle_variance_updates_enabled = nullptr)
{
    auto state = std::make_shared<detail::LazyPotentialOracleState>(
        std::move(potential_factory));
    return [state, atomic_numbers = std::move(atomic_numbers), box,
            &oracle_call_counter, oracle_seconds, oracle_variance_mean,
            oracle_variance_updates_enabled](
               const Eigen::VectorXd& positions)
               -> std::pair<double, Eigen::VectorXd> {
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
        double variance = 0.0;
        const auto oracle_t0 = std::chrono::steady_clock::now();
        state->potential->force(n_atoms, positions.data(),
                                atomic_numbers.data(), forces.data(), &energy,
                                &variance, box.data());
        if (oracle_seconds) {
            *oracle_seconds +=
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - oracle_t0)
                    .count();
        }
        ++oracle_call_counter;
        const bool record_variance =
            !oracle_variance_updates_enabled ||
            *oracle_variance_updates_enabled;
        if (record_variance && oracle_variance_mean &&
            std::isfinite(variance) &&
            variance > 0.0) {
            ++state->variance_samples;
            const double n = static_cast<double>(state->variance_samples);
            *oracle_variance_mean += (variance - *oracle_variance_mean) / n;
        }
        return {energy, -forces};
    };
}

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_LAZYPOTENTIALORACLE_H_
