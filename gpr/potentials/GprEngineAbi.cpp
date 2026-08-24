// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// libgpr_engine.so: the learning GP behind the generic rgpot engine C
// ABI (gpr_optim-trg7). A host that can dlopen a potential plugin --
// eOn through GenericEngineLoader, ASE through the rgpot bindings --
// gets learn-on-the-fly with no loop ownership and no knowledge of
// the GP: it supplies the oracle through the callbacks struct and
// calls force() as usual.

#define RGPOT_ENGINE_BUILD
#include "rgpot_engine_c_abi.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "ActiveGP.h"
#include "gpr/neb/Session.h"

struct RgpotEnginePot {
    std::shared_ptr<gpr::neb::ActiveLearningSession> session;
    std::unique_ptr<pot::ActiveGP> surrogate;
    RgpotEngineCallbacks callbacks{};
    bool callbacks_set = false;
    pot::ActiveGP::Config config;
    std::string reactant_path;
};

namespace {

void set_err(char* errbuf, std::size_t errlen, const char* msg)
{
    if (errbuf == nullptr || errlen == 0) return;
    std::snprintf(errbuf, errlen, "%s", msg != nullptr ? msg : "unknown");
}

/// Build the surrogate on first use: the oracle only exists once the
/// host has registered its callbacks.
bool ensure_surrogate(RgpotEnginePot* pot, char* errbuf, std::size_t errlen)
{
    if (pot->surrogate) return true;
    if (!pot->callbacks_set || pot->callbacks.oracle == nullptr) {
        set_err(errbuf, errlen,
                "gpr engine: no oracle; call rgpot_engine_set_callbacks first");
        return false;
    }
    RgpotEngineCallbacks cb = pot->callbacks;
    auto oracle = [cb](long n_atoms, const double* positions,
                       const int* atomic_nrs, const double* box,
                       double* energy, double* forces) -> int {
        return cb.oracle(cb.ctx, n_atoms, positions, atomic_nrs, forces,
                         energy, box);
    };
    try {
        pot->surrogate = std::make_unique<pot::ActiveGP>(
            pot->session, std::move(oracle), pot->config);
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return false;
    }
    if (cb.on_acquire != nullptr) {
        pot->surrogate->setAcquireHook(
            [cb](pot::ActiveGP::AcquireReason reason) {
                rgpot_engine_acquire_reason r = RGPOT_ACQUIRE_VARIANCE;
                switch (reason) {
                case pot::ActiveGP::AcquireReason::Certify:
                    r = RGPOT_ACQUIRE_CERTIFY;
                    break;
                case pot::ActiveGP::AcquireReason::Batch:
                    r = RGPOT_ACQUIRE_BATCH;
                    break;
                case pot::ActiveGP::AcquireReason::Reject:
                    r = RGPOT_ACQUIRE_REJECT;
                    break;
                default:
                    break;
                }
                cb.on_acquire(cb.ctx, r);
            });
    }
    if (cb.on_model_update != nullptr) {
        pot->surrogate->setModelUpdateHook([cb](std::uint64_t epoch) {
            cb.on_model_update(cb.ctx, epoch);
        });
    }
    return true;
}

}  // namespace

extern "C" {

int rgpot_engine_abi_version(void) { return RGPOT_ENGINE_ABI_VERSION; }

int rgpot_engine_available(void) { return 1; }

RgpotEnginePot* rgpot_engine_create(const void* config, std::size_t config_len,
                                    char* errbuf, std::size_t errlen)
{
    // The config arm is a capnp GprParams message whose oracle field
    // is a nested PotentialSpec; until that schema lands the engine
    // takes its defaults and the host supplies the oracle through the
    // callbacks struct.
    (void)config;
    (void)config_len;
    try {
        auto pot = std::make_unique<RgpotEnginePot>();
        pot->session = std::make_shared<gpr::neb::ActiveLearningSession>();
        return pot.release();
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return nullptr;
    }
}

void rgpot_engine_destroy(RgpotEnginePot* pot) { delete pot; }

int rgpot_engine_set_callbacks(RgpotEnginePot* pot,
                               const RgpotEngineCallbacks* callbacks)
{
    if (pot == nullptr || callbacks == nullptr) return -1;
    if (callbacks->oracle == nullptr) return -1;
    pot->callbacks = *callbacks;
    pot->callbacks_set = true;
    pot->surrogate.reset();
    return 0;
}

unsigned long long rgpot_engine_model_state(const RgpotEnginePot* pot)
{
    if (pot == nullptr || !pot->surrogate) return 0;
    return pot->surrogate->modelState();
}

int rgpot_engine_force(RgpotEnginePot* pot, long nAtoms,
                       const double* positions, const int* atomicNrs,
                       double* forces, double* energy, double* variance,
                       const double* box,
                       rgpot_engine_coord_transform transform,
                       void* transform_user)
{
    if (pot == nullptr || positions == nullptr || forces == nullptr ||
        energy == nullptr || nAtoms <= 0) {
        return -1;
    }
    char err[512] = {0};
    if (!ensure_surrogate(pot, err, sizeof err)) {
        std::fprintf(stderr, "rgpot_engine_force(gpr): %s\n", err);
        return -1;
    }
    std::vector<double> R(positions, positions + 3 * nAtoms);
    std::vector<double> cell(9, 0.0);
    if (box != nullptr) std::copy(box, box + 9, cell.begin());
    if (transform != nullptr) {
        const int rc = transform(transform_user, nAtoms, R.data(), cell.data());
        if (rc != 0) return rc;
    }
    try {
        return pot->surrogate->force(nAtoms, R.data(), atomicNrs, forces,
                                     energy, variance,
                                     box != nullptr ? cell.data() : nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rgpot_engine_force(gpr): %s\n", e.what());
        return -2;
    }
}

int rgpot_engine_force_batch(RgpotEnginePot* pot, long nSystems, long nAtoms,
                             const double* positions, const int* atomicNrs,
                             double* forces, double* energies,
                             double* variances, const double* boxes,
                             rgpot_engine_coord_transform transform,
                             void* transform_user)
{
    if (pot == nullptr || positions == nullptr || forces == nullptr ||
        energies == nullptr || nSystems <= 0 || nAtoms <= 0) {
        return -1;
    }
    char err[512] = {0};
    if (!ensure_surrogate(pot, err, sizeof err)) {
        std::fprintf(stderr, "rgpot_engine_force_batch(gpr): %s\n", err);
        return -1;
    }
    const std::size_t stride = static_cast<std::size_t>(nAtoms) * 3;
    std::vector<double> R(positions, positions + stride * nSystems);
    std::vector<double> cells(9 * static_cast<std::size_t>(nSystems), 0.0);
    if (boxes != nullptr) {
        std::copy(boxes, boxes + 9 * nSystems, cells.begin());
    }
    if (transform != nullptr) {
        for (long s = 0; s < nSystems; ++s) {
            const int rc = transform(transform_user, nAtoms, R.data() + s * stride,
                                     cells.data() + s * 9);
            if (rc != 0) return rc;
        }
    }
    try {
        return pot->surrogate->forceBatch(
            nSystems, nAtoms, R.data(), atomicNrs, forces, energies, variances,
            boxes != nullptr ? cells.data() : nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rgpot_engine_force_batch(gpr): %s\n", e.what());
        return -2;
    }
}

int rgpot_engine_hint(RgpotEnginePot* pot, const void* msg,
                      std::size_t msg_len, char* errbuf, std::size_t errlen)
{
    // The hint arm is the host-initiated incorporation boundary. The
    // capnp payload is reserved for tunables; an empty hint means
    // "incorporate now".
    (void)msg;
    (void)msg_len;
    if (pot == nullptr) {
        set_err(errbuf, errlen, "gpr engine: null potential");
        return -1;
    }
    if (!pot->surrogate) return 0;
    try {
        pot->surrogate->incorporate();
        return 0;
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return -2;
    }
}

}  // extern "C"
