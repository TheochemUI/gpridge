// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "EonRelaxClient.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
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
    destroy();
    if (lib_ != nullptr) {
        dlclose(lib_);
        lib_ = nullptr;
    }
    run_ = nullptr;
    step_ = nullptr;
    reset_ = nullptr;
    set_epoch_ = nullptr;
    last_error_ = nullptr;
    destroy_ = nullptr;
    create_ = nullptr;
    lib_ = dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib_ == nullptr) {
        const char* err = dlerror();
        message_ = err != nullptr ? err : "dlopen failed";
        return false;
    }
    auto* stamp =
        reinterpret_cast<abi_stamp_fn>(dlsym(lib_, "eon_relax_abi_stamp"));
    auto* available =
        reinterpret_cast<available_fn>(dlsym(lib_, "eon_relax_available"));
    create_ = reinterpret_cast<create_fn>(dlsym(lib_, "eon_relax_create"));
    run_ = reinterpret_cast<run_fn>(dlsym(lib_, "eon_relax_run"));
    step_ = reinterpret_cast<step_fn>(dlsym(lib_, "eon_relax_step"));
    reset_ = reinterpret_cast<reset_fn>(dlsym(lib_, "eon_relax_reset"));
    set_epoch_ = reinterpret_cast<set_epoch_fn>(
        dlsym(lib_, "eon_relax_set_surface_epoch"));
    last_error_ =
        reinterpret_cast<last_error_fn>(dlsym(lib_, "eon_relax_last_error"));
    destroy_ = reinterpret_cast<destroy_fn>(dlsym(lib_, "eon_relax_destroy"));
    if (stamp == nullptr || available == nullptr || create_ == nullptr ||
        run_ == nullptr || step_ == nullptr || reset_ == nullptr ||
        set_epoch_ == nullptr || last_error_ == nullptr ||
        destroy_ == nullptr) {
        message_ = "mandatory eon_relax symbols missing";
        dlclose(lib_);
        lib_ = nullptr;
        run_ = nullptr;
        return false;
    }
    if (stamp(&stamp_) != 0 || stamp_.major != EON_RELAX_ABI_MAJOR ||
        stamp_.minor < EON_RELAX_ABI_MINOR) {
        message_ = "eon_relax ABI stamp mismatch";
        dlclose(lib_);
        lib_ = nullptr;
        run_ = nullptr;
        return false;
    }
    if (available() == 0) {
        message_ = "eon_relax reports unavailable";
        dlclose(lib_);
        lib_ = nullptr;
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

int EonRelaxClient::step(eon_relax_band_t& band, eon_relax_surface_fn surface,
                         void* user, eon_relax_outcome_t& outcome)
{
    if (!created()) {
        message_ = "engine instance not created";
        return EON_RELAX_NULL_ENGINE;
    }
    return step_(engine_, &band, surface, user, &outcome);
}

int EonRelaxClient::reset()
{
    if (!created()) {
        message_ = "engine instance not created";
        return EON_RELAX_NULL_ENGINE;
    }
    return reset_(engine_);
}

int EonRelaxClient::setSurfaceEpoch(std::uint64_t epoch)
{
    if (!created()) {
        message_ = "engine instance not created";
        return EON_RELAX_NULL_ENGINE;
    }
    return set_epoch_(engine_, epoch);
}

int EonRelaxClient::lastError() const
{
    if (!created() || last_error_ == nullptr) return EON_RELAX_NULL_ENGINE;
    return last_error_(engine_);
}

void EonRelaxClient::destroy()
{
    if (engine_ != nullptr && destroy_ != nullptr) {
        destroy_(engine_);
    }
    engine_ = nullptr;
}

int gprMeanSurfaceCallback(void* user,
                           eon_relax_surface_request_t* req) noexcept
{
    if (user == nullptr || req == nullptr || req->positions == nullptr ||
        req->atomic_nrs == nullptr || req->boxes == nullptr ||
        req->energies == nullptr || req->forces == nullptr ||
        req->n_images <= 0 || req->n_atoms <= 0) {
        return -1;
    }
    if (req->version.major != EON_RELAX_ABI_MAJOR) {
        return -1;
    }
    try {
        auto* surface = static_cast<pot::GprMeanPotential*>(user);
        if (req->n_images > std::numeric_limits<long>::max() ||
            req->n_atoms > std::numeric_limits<long>::max() / 3) {
            return -1;
        }
        const long n_images = static_cast<long>(req->n_images);
        const long n_atoms = static_cast<long>(req->n_atoms);
        const long dof = 3 * n_atoms;
        if (n_images > std::numeric_limits<long>::max() / dof ||
            n_images > std::numeric_limits<long>::max() / 9) {
            return -1;
        }
        std::vector<int> atomic_nrs(req->atomic_nrs, req->atomic_nrs + n_atoms);
        // Publish nothing until every image succeeds. A later failure
        // must leave the caller buffers as they were.
        std::vector<double> scratch_energies(
            static_cast<std::size_t>(n_images));
        std::vector<double> scratch_forces(static_cast<std::size_t>(n_images) *
                                           static_cast<std::size_t>(dof));
        std::vector<double> scratch_variances;
        if (req->variances != nullptr)
            scratch_variances.resize(static_cast<std::size_t>(n_images));
        for (long i = 0; i < n_images; ++i) {
            double variance = 0.0;
            surface->force(n_atoms, req->positions + i * dof, atomic_nrs.data(),
                           scratch_forces.data() + i * dof,
                           &scratch_energies[static_cast<std::size_t>(i)],
                           req->variances != nullptr ? &variance : nullptr,
                           req->boxes + i * 9);
            // Same acceptance rule as energyVarianceToRms. A rejected
            // raw variance must fail before any caller buffer or the
            // epoch is written. A tiny negative value may stay raw.
            if (req->variances != nullptr &&
                !pot::energyVarianceAccepted(variance))
                return -1;
            if (req->variances != nullptr)
                scratch_variances[static_cast<std::size_t>(i)] = variance;
        }
        std::copy_n(scratch_energies.data(), n_images, req->energies);
        std::copy_n(
            scratch_forces.data(),
            static_cast<std::size_t>(n_images) * static_cast<std::size_t>(dof),
            req->forces);
        if (req->variances != nullptr)
            std::copy_n(scratch_variances.data(), n_images, req->variances);
        if (req->epoch_out != nullptr)
            *req->epoch_out = surface->surfaceEpoch();
        return 0;
    } catch (...) {
        return -1;
    }
}

}  // namespace neb
}  // namespace gpr
