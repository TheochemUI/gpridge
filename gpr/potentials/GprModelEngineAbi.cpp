// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#define RGPOT_ENGINE_BUILD
#include "rgpot_engine_c_abi.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#include "gpr/capi/gpr_optim_c.h"

struct RgpotEnginePot {
    gpr_model_t model = nullptr;
};

namespace {
void setError(char* buffer, std::size_t capacity, const std::string& message)
{
    if (buffer != nullptr && capacity != 0)
        std::snprintf(buffer, capacity, "%s", message.c_str());
}
}  // namespace

extern "C" {

int rgpot_engine_abi_version(void)
{
    return RGPOT_ENGINE_ABI_VERSION;
}

int rgpot_engine_available(void)
{
    return 1;
}

RgpotEnginePot* rgpot_engine_create(const void* config, std::size_t config_len,
                                    char* errbuf, std::size_t errlen)
{
    if (config == nullptr || config_len == 0) {
        setError(errbuf, errlen,
                 "gpr model engine config must contain the archive path");
        return nullptr;
    }
    try {
        const std::string path(static_cast<const char*>(config), config_len);
        gpr_model_t model = gpr_model_load(path.c_str());
        if (model == nullptr) {
            setError(errbuf, errlen, gpr_last_error());
            return nullptr;
        }
        auto* result = new RgpotEnginePot;
        result->model = model;
        return result;
    } catch (const std::exception& error) {
        setError(errbuf, errlen, error.what());
        return nullptr;
    }
}

void rgpot_engine_destroy(RgpotEnginePot* potential)
{
    if (potential != nullptr) gpr_model_destroy(potential->model);
    delete potential;
}

int rgpot_engine_force(RgpotEnginePot* potential, long n_atoms,
                       const double* positions, const int* atomic_numbers,
                       double* forces, double* energy, double* variance,
                       const double* box, rgpot_engine_coord_transform transform,
                       void* transform_user)
{
    if (potential == nullptr || positions == nullptr ||
        atomic_numbers == nullptr || forces == nullptr || energy == nullptr ||
        box == nullptr || n_atoms <= 0 ||
        n_atoms > std::numeric_limits<int>::max() / 3)
        return -1;
    try {
        const auto n_coords = static_cast<std::size_t>(3 * n_atoms);
        std::vector<double> query(positions, positions + n_coords);
        double transformed_box[9]{};
        if (box != nullptr) std::copy_n(box, 9, transformed_box);
        if (transform != nullptr) {
            const int status = transform(transform_user, n_atoms, query.data(),
                                         transformed_box);
            if (status != 0) return status;
        }
        std::vector<double> gradients(n_coords);
        std::vector<double> gradient_variances(n_coords);
        double energy_variance = 0.0;
        const int status = gpr_model_predict_full_checked(
            potential->model, query.data(), n_coords, energy, gradients.data(),
            gradients.size(), &energy_variance, gradient_variances.data(),
            gradient_variances.size(), static_cast<int>(n_coords));
        if (status != GPR_SUCCESS) return 1;
        for (std::size_t i = 0; i < n_coords; ++i)
            forces[i] = -gradients[i];
        if (variance != nullptr) *variance = energy_variance;
        (void)transform_user;
        return 0;
    } catch (const std::exception&) {
        return 1;
    }
}

RGPOT_ENGINE_API int rgpot_engine_force_with_uncertainty(
    RgpotEnginePot* potential, long n_atoms, const double* positions,
    const int* atomic_numbers, double* forces, double* force_variances,
    double* energy, double* energy_variance, const double* box,
    rgpot_engine_coord_transform transform, void* transform_user)
{
    if (potential == nullptr || positions == nullptr ||
        atomic_numbers == nullptr || forces == nullptr ||
        force_variances == nullptr || energy == nullptr ||
        energy_variance == nullptr || box == nullptr || n_atoms <= 0 ||
        n_atoms > std::numeric_limits<int>::max() / 3)
        return -1;
    try {
        const auto n_coords = static_cast<std::size_t>(3 * n_atoms);
        std::vector<double> query(positions, positions + n_coords);
        double transformed_box[9]{};
        if (box != nullptr) std::copy_n(box, 9, transformed_box);
        if (transform != nullptr) {
            const int status = transform(transform_user, n_atoms, query.data(),
                                         transformed_box);
            if (status != 0) return status;
        }
        std::vector<double> gradients(n_coords);
        std::vector<double> gradient_variances(n_coords);
        const int status = gpr_model_predict_full_checked(
            potential->model, query.data(), n_coords, energy, gradients.data(),
            gradients.size(), energy_variance, gradient_variances.data(),
            gradient_variances.size(), static_cast<int>(n_coords));
        if (status != GPR_SUCCESS) return 1;
        for (std::size_t i = 0; i < n_coords; ++i) {
            forces[i] = -gradients[i];
            force_variances[i] = gradient_variances[i];
        }
        return 0;
    } catch (const std::exception&) {
        return 1;
    }
}

const char* rgpot_engine_name(void)
{
    return "gpridge";
}

}  // extern "C"
