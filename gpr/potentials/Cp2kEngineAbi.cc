// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// CP2K engine behind the generic rgpot engine C ABI. The calculator itself
// is libcp2kc_rgpot.so, the libcp2k shim, loaded by CP2KPot from
// CP2KParams.enginePath, CP2KC_LIBRARY or RGPOT_CP2K_ENGINE.

#define RGPOT_ENGINE_BUILD
#include <capnp/message.h>
#include <capnp/serialize.h>

#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "rgpot/CP2KPot/CP2KPot.hpp"
#include "rgpot/ForceStructs.hpp"
#include "rgpot/engine_c_abi.h"
#include "rgpot/rpc/Potentials.capnp.h"

struct RgpotEnginePot {
    std::unique_ptr<rgpot::CP2KPot> impl;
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
                "rgpot_engine_create(cp2k): capnp CP2KParams message required");
        return nullptr;
    }
    try {
        const kj::ArrayPtr<const capnp::word> words(
            reinterpret_cast<const capnp::word*>(config),
            config_len / sizeof(capnp::word));
        capnp::FlatArrayMessageReader reader(words);
        const auto params = reader.getRoot<::CP2KParams>();
        auto pot = std::make_unique<RgpotEnginePot>();
        pot->impl = std::make_unique<rgpot::CP2KPot>(params);
        // A missing shim or a template without its geometry tokens is a
        // create failure, not a failure of the first force call.
        if (!pot->impl->available()) {
            const std::string why =
                "rgpot_engine_create(cp2k): " + pot->impl->loadError();
            set_err(errbuf, errlen, why.c_str());
            return nullptr;
        }
        return pot.release();
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return nullptr;
    } catch (...) {
        set_err(errbuf, errlen, "rgpot_engine_create(cp2k): unknown exception");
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
    } catch (const rgpot::CP2KScfError& e) {
        // Every rank of the calculator agrees the SCF did not converge; the
        // caller may reject the geometry and continue.
        std::fprintf(stderr, "rgpot_engine_force(cp2k): %s\n", e.what());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rgpot_engine_force(cp2k): %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "rgpot_engine_force(cp2k): unknown exception\n");
        return -1;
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
