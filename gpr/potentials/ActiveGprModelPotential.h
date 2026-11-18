// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "GprModelPotential.h"

namespace pot {

/// Online-learning wrapper over the plain saved-model rgpot potential.
///
/// Every surrogate prediction and update crosses the extent-checked gpridge C
/// ABI. The wrapped oracle remains an ordinary rgpot PotentialBase.
class ActiveGprModelPotential final : public rgpot::PotentialBase {
public:
    struct Config {
        /// Query when posterior energy variance exceeds this value in eV^2.
        /// Non-positive disables this gate.
        double energy_variance_threshold = 0.0;
        /// Query when any force-component variance exceeds this value in
        /// (eV/Angstrom)^2. Non-positive disables this gate.
        double force_variance_threshold = 0.0;

        [[nodiscard]] static Config defaults()
        {
            return {};
        }
        Config& with_energy_variance_threshold(double value)
        {
            if (!std::isfinite(value))
                throw std::invalid_argument(
                    "energy variance threshold must be finite");
            energy_variance_threshold = value;
            return *this;
        }
        Config& with_force_variance_threshold(double value)
        {
            if (!std::isfinite(value))
                throw std::invalid_argument(
                    "force variance threshold must be finite");
            force_variance_threshold = value;
            return *this;
        }
    };

    ActiveGprModelPotential(const std::string& model_path,
                            std::shared_ptr<rgpot::PotentialBase> oracle,
                            Config config);
    ActiveGprModelPotential(const std::string& model_path,
                            std::shared_ptr<rgpot::PotentialBase> oracle)
        : ActiveGprModelPotential(model_path, std::move(oracle), Config{})
    {
    }

    [[nodiscard]] GprModelPotential::Prediction predict(
        const rgpot::types::AtomMatrix& positions) const;

    /// Evaluate the surrogate, acquiring and incorporating the oracle result
    /// when either configured posterior-variance gate is exceeded.
    [[nodiscard]] GprModelPotential::Prediction evaluate(
        const rgpot::types::AtomMatrix& positions,
        const std::vector<int>& atomic_numbers,
        const std::array<std::array<double, 3>, 3>& box);

    /// Evaluate ground truth, append the observation through the checked C
    /// update call, and return the exact result with zero posterior variance.
    [[nodiscard]] GprModelPotential::Prediction evaluateOracle(
        const rgpot::types::AtomMatrix& positions,
        const std::vector<int>& atomic_numbers,
        const std::array<std::array<double, 3>, 3>& box);

    std::tuple<double, rgpot::types::AtomMatrix, double> operator()(
        const rgpot::types::AtomMatrix& positions,
        const std::vector<int>& atomic_numbers,
        const std::array<std::array<double, 3>, 3>& box) override;

    [[nodiscard]] std::uint64_t oracleCalls() const noexcept
    {
        return oracle_calls_;
    }

private:
    GprModelPotential model_;
    std::shared_ptr<rgpot::PotentialBase> oracle_;
    Config config_;
    std::uint64_t oracle_calls_ = 0;
};

}  // namespace pot
