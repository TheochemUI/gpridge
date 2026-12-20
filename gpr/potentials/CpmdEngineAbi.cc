// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// CPMD engine behind the generic rgpot engine C ABI. The calculator itself
// is libcpmdc.so, loaded by CPMDPot from CPMDParams.enginePath.

#define RGPOT_ENGINE_BUILD
#include <capnp/message.h>
#include <capnp/serialize.h>

#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <vector>

#include "rgpot/CPMDPot/CPMDPot.hpp"
#include "rgpot/ForceStructs.hpp"
#include "rgpot/engine_c_abi.h"
#include "rgpot/rpc/Potentials.capnp.h"

struct RgpotEnginePot {
    std::unique_ptr<rgpot::CPMDPot> impl;
};

static void set_err(char* errbuf, size_t errlen, const char* msg)
{
    if (errbuf == nullptr || errlen == 0) return;
    std::snprintf(errbuf, errlen, "%s", msg != nullptr ? msg : "unknown");
}

extern "C" {

int rgpot_engine_abi_version(void)
{
    return RGPOT_ENGINE_ABI_VERSION;
}

int rgpot_engine_available(void)
{
    return 1;
}

RgpotEnginePot* rgpot_engine_create(const void* config, size_t config_len,
                                    char* errbuf, size_t errlen)
{
    if (config == nullptr || config_len == 0 ||
        config_len % sizeof(capnp::word) != 0) {
        set_err(errbuf, errlen,
                "rgpot_engine_create(cpmd): capnp CPMDParams message required");
        return nullptr;
    }
    try {
        const kj::ArrayPtr<const capnp::word> words(
            reinterpret_cast<const capnp::word*>(config),
            config_len / sizeof(capnp::word));
        capnp::FlatArrayMessageReader reader(words);
        const auto params = reader.getRoot<::CPMDParams>();
        auto pot = std::make_unique<RgpotEnginePot>();
        pot->impl = std::make_unique<rgpot::CPMDPot>(params);
        if (!pot->impl->available()) {
            set_err(errbuf, errlen,
                    "rgpot_engine_create(cpmd): libcpmdc did not load or "
                    "refused the session");
            return nullptr;
        }
        return pot.release();
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return nullptr;
    } catch (...) {
        set_err(errbuf, errlen, "rgpot_engine_create(cpmd): unknown exception");
        return nullptr;
    }
}

void rgpot_engine_destroy(RgpotEnginePot* pot)
{
    delete pot;
}

int rgpot_engine_force(RgpotEnginePot* pot, long nAtoms,
                       const double* positions, const int* atomicNrs,
                       double* forces, double* energy, double* variance,
                       const double* box,
                       rgpot_engine_coord_transform transform,
                       void* transform_user)
{
    if (pot == nullptr || pot->impl == nullptr || positions == nullptr ||
        atomicNrs == nullptr || forces == nullptr || energy == nullptr ||
        box == nullptr || nAtoms <= 0 ||
        nAtoms > std::numeric_limits<long>::max() / 3) {
        return 1;
    }
    try {
        std::vector<double> R(positions, positions + 3 * nAtoms);
        std::vector<double> cell(box, box + 9);
        if (transform != nullptr) {
            const int rc =
                transform(transform_user, nAtoms, R.data(), cell.data());
            if (rc != 0) return rc;
        }
        std::vector<double> Fbuf(static_cast<size_t>(nAtoms) * 3);
        rgpot::ForceOut out{Fbuf.data(), 0.0, 0.0};
        const rgpot::ForceInput in{static_cast<size_t>(nAtoms), R.data(),
                                   atomicNrs, cell.data()};
        pot->impl->forceImpl(in, &out);
        *energy = out.energy;
        if (variance != nullptr) *variance = out.variance;
        std::memcpy(forces, Fbuf.data(), Fbuf.size() * sizeof(double));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rgpot_engine_force(cpmd): %s\n", e.what());
        return 2;
    } catch (...) {
        std::fprintf(stderr, "rgpot_engine_force(cpmd): unknown exception\n");
        return 2;
    }
}

int rgpot_engine_force_batch(RgpotEnginePot* pot, long nSystems, long nAtoms,
                             const double* positions, const int* atomicNrs,
                             double* forces, double* energies,
                             double* variances, const double* boxes,
                             rgpot_engine_coord_transform transform,
                             void* transform_user)
{
    if (nSystems <= 0 || nAtoms <= 0 || pot == nullptr ||
        positions == nullptr || atomicNrs == nullptr || forces == nullptr ||
        energies == nullptr || boxes == nullptr ||
        nAtoms > std::numeric_limits<long>::max() / 3 ||
        nSystems > std::numeric_limits<long>::max() / 9 ||
        nSystems > std::numeric_limits<long>::max() / (nAtoms * 3)) {
        return 1;
    }
    const size_t stride = static_cast<size_t>(nAtoms) * 3;
    for (long i = 0; i < nSystems; ++i) {
        const int rc = rgpot_engine_force(
            pot, nAtoms, positions + i * static_cast<long>(stride), atomicNrs,
            forces + i * static_cast<long>(stride), energies + i,
            variances != nullptr ? variances + i : nullptr, boxes + i * 9,
            transform, transform_user);
        if (rc != 0) return rc;
    }
    return 0;
}

}  // extern "C"
