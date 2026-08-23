// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "EonRelaxClient.h"

#include <dlfcn.h>

#include <cstdlib>
#include <vector>

#include "../potentials/GprMeanPotential.h"

namespace gpr {
namespace neb {

EonRelaxClient::~EonRelaxClient()
{
    destroy();
    if (lib_ != nullptr) {
        dlclose(lib_);
        lib_ = nullptr;
    }
}

bool EonRelaxClient::load(const std::string& path)
{
    std::string resolved = path;
    if (resolved.empty()) {
        const char* env = std::getenv("GPR_EON_RELAX_ENGINE");
        if (env != nullptr) resolved = env;
    }
    if (resolved.empty()) {
        message_ = "no engine path: pass one or set GPR_EON_RELAX_ENGINE";
        return false;
    }
    lib_ = dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib_ == nullptr) {
        const char* err = dlerror();
        message_ = err != nullptr ? err : "dlopen failed";
        return false;
    }
    auto* stamp = reinterpret_cast<abi_stamp_fn>(
        dlsym(lib_, "eon_relax_abi_stamp"));
    auto* available =
        reinterpret_cast<available_fn>(dlsym(lib_, "eon_relax_available"));
    create_ = reinterpret_cast<create_fn>(dlsym(lib_, "eon_relax_create"));
    run_ = reinterpret_cast<run_fn>(dlsym(lib_, "eon_relax_run"));
    destroy_ = reinterpret_cast<destroy_fn>(dlsym(lib_, "eon_relax_destroy"));
    if (stamp == nullptr || available == nullptr || create_ == nullptr ||
        run_ == nullptr || destroy_ == nullptr) {
        message_ = "mandatory eon_relax symbols missing";
        run_ = nullptr;
        return false;
    }
    if (stamp(&stamp_) != 0 || stamp_.major != EON_RELAX_ABI_MAJOR ||
        stamp_.layout_revision != EON_RELAX_ABI_LAYOUT) {
        message_ = "eon_relax ABI stamp mismatch";
        run_ = nullptr;
        return false;
    }
    if (available() == 0) {
        message_ = "eon_relax reports unavailable";
        run_ = nullptr;
        return false;
    }
    message_.clear();
    return true;
}

bool EonRelaxClient::create(const void* config, std::size_t config_len)
{
    if (!loaded()) {
        message_ = "engine library not loaded";
        return false;
    }
    destroy();
    char errbuf[1024] = {0};
    engine_ = create_(config, config_len, errbuf, sizeof errbuf);
    if (engine_ == nullptr) {
        message_ = errbuf[0] != '\0' ? errbuf : "eon_relax_create failed";
        return false;
    }
    message_.clear();
    return true;
}

int EonRelaxClient::run(eon_relax_band_t& band, eon_relax_surface_fn surface,
                        void* user, eon_relax_outcome_t& outcome)
{
    if (!created()) {
        message_ = "engine instance not created";
        return EON_RELAX_NULL_ENGINE;
    }
    return run_(engine_, &band, surface, user, &outcome);
}

void EonRelaxClient::destroy()
{
    if (engine_ != nullptr && destroy_ != nullptr) {
        destroy_(engine_);
    }
    engine_ = nullptr;
}

int gprMeanSurfaceCallback(void* user, long n_images, long n_atoms,
                           const double* positions, const int* atomic_nrs,
                           const double* boxes, const long* /*image_ids*/,
                           double* energies, double* forces, double* variances,
                           std::uint64_t* epoch_out)
{
    if (user == nullptr || positions == nullptr || atomic_nrs == nullptr ||
        boxes == nullptr || energies == nullptr || forces == nullptr ||
        n_images <= 0 || n_atoms <= 0) {
        return -1;
    }
    auto* surface = static_cast<pot::GprMeanPotential*>(user);
    const long dof = 3 * n_atoms;
    for (long i = 0; i < n_images; ++i) {
        double variance = 0.0;
        surface->force(n_atoms, positions + i * dof, atomic_nrs,
                       forces + i * dof, energies + i,
                       variances != nullptr ? &variance : nullptr,
                       boxes + i * 9);
        if (variances != nullptr) variances[i] = variance;
    }
    if (epoch_out != nullptr) *epoch_out = surface->surfaceEpoch();
    return 0;
}

}  // namespace neb
}  // namespace gpr
