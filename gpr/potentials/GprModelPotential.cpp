// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "GprModelPotential.h"

#include <limits>
#include <stdexcept>

static_assert(GPR_C_ABI_MAJOR == 1 && GPR_C_ABI_MINOR >= 11,
              "GprModelPotential requires the extent-checked C model ABI");

namespace pot {

void GprModelPotential::ModelDeleter::operator()(
    gpr_model_s* model) const noexcept
{
    if (owned) gpr_model_destroy(model);
}

GprModelPotential::GprModelPotential(gpr_model_t model)
    : rgpot::PotentialBase(rgpot::PotType::UNKNOWN),
      model_(model, ModelDeleter{false})
{
    if (model == nullptr)
        throw std::invalid_argument("GprModelPotential: null model");
    if (gpr_abi_check(1, 11) != GPR_SUCCESS)
        throw std::runtime_error("GprModelPotential: " +
                                 std::string(gpr_last_error()));
}

GprModelPotential::GprModelPotential(const std::string& path)
    : rgpot::PotentialBase(rgpot::PotType::UNKNOWN),
      model_(gpr_model_load(path.c_str()), ModelDeleter{true})
{
    if (!model_)
        throw std::invalid_argument("GprModelPotential: " +
                                    std::string(gpr_last_error()));
    if (gpr_abi_check(1, 11) != GPR_SUCCESS)
        throw std::runtime_error("GprModelPotential: " +
                                 std::string(gpr_last_error()));
}

GprModelPotential::Prediction GprModelPotential::predict(
    const rgpot::types::AtomMatrix& positions) const
{
    const std::size_t n_coords = positions.size();
    if (positions.cols() != 3 || n_coords == 0)
        throw std::invalid_argument(
            "GprModelPotential: positions must be a nonempty N x 3 matrix");
    if (n_coords > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error(
            "GprModelPotential: coordinate count exceeds the C ABI");
    Prediction result;
    result.forces = rgpot::types::AtomMatrix(positions.rows(), 3);
    result.force_variances = rgpot::types::AtomMatrix(positions.rows(), 3);
    std::vector<double> gradients(n_coords);
    std::vector<double> gradient_variances(n_coords);
    const int status = gpr_model_predict_full_checked(
        model_.get(), positions.data(), n_coords, &result.energy,
        gradients.data(), gradients.size(), &result.energy_variance,
        gradient_variances.data(), gradient_variances.size(),
        static_cast<int>(n_coords));
    if (status != GPR_SUCCESS)
        throw std::runtime_error("GprModelPotential: " +
                                 std::string(gpr_last_error()));
    for (std::size_t i = 0; i < n_coords; ++i) {
        result.forces.data()[i] = -gradients[i];
        // Var(-G) = Var(G).
        result.force_variances.data()[i] = gradient_variances[i];
    }
    return result;
}

std::tuple<double, rgpot::types::AtomMatrix, double>
GprModelPotential::operator()(
    const rgpot::types::AtomMatrix& positions,
    const std::vector<int>& atomic_numbers,
    const std::array<std::array<double, 3>, 3>&)
{
    if (atomic_numbers.size() != positions.rows())
        throw std::invalid_argument(
            "GprModelPotential: one atomic number is required per atom");
    auto result = predict(positions);
    return {result.energy, std::move(result.forces), result.energy_variance};
}

std::unique_ptr<rgpot::PotentialBase> loadGprModelPotential(
    const std::string& path)
{
    return std::make_unique<GprModelPotential>(path);
}

}  // namespace pot
