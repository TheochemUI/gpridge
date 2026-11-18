// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ActiveGprModelPotential.h"

#include <limits>
#include <stdexcept>
#include <vector>

namespace pot {

ActiveGprModelPotential::ActiveGprModelPotential(
    const std::string& model_path,
    std::shared_ptr<rgpot::PotentialBase> oracle, Config config)
    : rgpot::PotentialBase(rgpot::PotType::UNKNOWN),
      model_(model_path),
      oracle_(std::move(oracle)),
      config_(config)
{
    if (!oracle_)
        throw std::invalid_argument("ActiveGprModelPotential: null oracle");
}

GprModelPotential::Prediction ActiveGprModelPotential::predict(
    const rgpot::types::AtomMatrix& positions) const
{
    return model_.predict(positions);
}

std::tuple<double, rgpot::types::AtomMatrix, double>
ActiveGprModelPotential::operator()(
    const rgpot::types::AtomMatrix& positions,
    const std::vector<int>& atomic_numbers,
    const std::array<std::array<double, 3>, 3>& box)
{
    auto result = evaluate(positions, atomic_numbers, box);
    return {result.energy, std::move(result.forces),
            result.energy_variance};
}

GprModelPotential::Prediction ActiveGprModelPotential::evaluate(
    const rgpot::types::AtomMatrix& positions,
    const std::vector<int>& atomic_numbers,
    const std::array<std::array<double, 3>, 3>& box)
{
    if (atomic_numbers.size() != positions.rows())
        throw std::invalid_argument(
            "ActiveGprModelPotential: one atomic number is required per atom");
    GprModelPotential::Prediction predicted = model_.predict(positions);
    bool acquire =
        config_.energy_variance_threshold > 0.0 &&
        predicted.energy_variance > config_.energy_variance_threshold;
    if (!acquire && config_.force_variance_threshold > 0.0) {
        for (std::size_t row = 0; row < predicted.force_variances.rows();
             ++row) {
            for (std::size_t column = 0;
                 column < predicted.force_variances.cols(); ++column) {
                if (predicted.force_variances(row, column) >
                    config_.force_variance_threshold) {
                    acquire = true;
                    break;
                }
            }
            if (acquire) break;
        }
    }
    if (!acquire) return predicted;

    return evaluateOracle(positions, atomic_numbers, box);
}

GprModelPotential::Prediction ActiveGprModelPotential::evaluateOracle(
    const rgpot::types::AtomMatrix& positions,
    const std::vector<int>& atomic_numbers,
    const std::array<std::array<double, 3>, 3>& box)
{
    if (atomic_numbers.size() != positions.rows())
        throw std::invalid_argument(
            "ActiveGprModelPotential: one atomic number is required per atom");
    auto [energy, forces, oracle_uncertainty] =
        (*oracle_)(positions, atomic_numbers, box);
    (void)oracle_uncertainty;
    ++oracle_calls_;
    const std::size_t n_coords = positions.size();
    if (n_coords > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "ActiveGprModelPotential: coordinate count exceeds the C ABI");
    std::vector<double> gradients(n_coords);
    for (std::size_t i = 0; i < n_coords; ++i)
        gradients[i] = -forces.data()[i];
    const int status = gpr_model_update_checked(
        model_.handle(), positions.data(), n_coords, &energy, 1,
        gradients.data(), gradients.size(), 1, static_cast<int>(n_coords));
    if (status != GPR_SUCCESS)
        throw std::runtime_error("ActiveGprModelPotential update: " +
                                 std::string(gpr_last_error()));
    GprModelPotential::Prediction acquired;
    acquired.energy = energy;
    acquired.forces = std::move(forces);
    acquired.energy_variance = 0.0;
    acquired.force_variances =
        rgpot::types::AtomMatrix::Zero(positions.rows(), 3);
    return acquired;
}

}  // namespace pot
