// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "NestedEngineOracle.h"

#include <dlfcn.h>

#include <cstring>

#include "rgpot_engine_c_abi.h"

namespace pot {

namespace {

using create_fn = RgpotEnginePot* (*)(const void*, std::size_t, char*,
                                      std::size_t);
using destroy_fn = void (*)(RgpotEnginePot*);
using force_fn = int (*)(RgpotEnginePot*, long, const double*, const int*,
                         double*, double*, double*, const double*,
                         rgpot_engine_coord_transform, void*);

}  // namespace

std::string engineLibraryForSpecArm(const std::string& arm)
{
    if (arm == "uma") return "libuma_engine.so";
    if (arm == "metatomic") return "libmetatomic_engine.so";
    if (arm == "nwchem") return "libnwchem_engine.so";
    if (arm == "cpmd") return "libcpmd_engine.so";
    if (arm == "lammps") return "liblammps_engine.so";
    // builtin carries its own library path when it needs one, and the
    // analytic potentials have no plugin at all.
    return {};
}

std::unique_ptr<NestedEngineOracle> NestedEngineOracle::open(
    const std::string& library, const std::vector<unsigned char>& config,
    std::string& err)
{
    if (library.empty()) {
        err = "no engine library for this oracle arm";
        return nullptr;
    }
    // RTLD_LOCAL, unlike the host's RTLD_GLOBAL: two engines may link
    // different builds of the same backend, and promoting one's symbols
    // to global would let it answer the other's calls.
    void* handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* e = dlerror();
        err = "dlopen " + library + ": " + (e != nullptr ? e : "unknown");
        return nullptr;
    }

    auto abi =
        reinterpret_cast<int (*)()>(dlsym(handle, "rgpot_engine_abi_version"));
    auto create =
        reinterpret_cast<create_fn>(dlsym(handle, "rgpot_engine_create"));
    auto destroy =
        reinterpret_cast<destroy_fn>(dlsym(handle, "rgpot_engine_destroy"));
    auto force =
        reinterpret_cast<force_fn>(dlsym(handle, "rgpot_engine_force"));
    if (abi == nullptr || create == nullptr || destroy == nullptr ||
        force == nullptr) {
        dlclose(handle);
        err = library + ": engine C ABI incomplete";
        return nullptr;
    }
    if (abi() != RGPOT_ENGINE_ABI_VERSION) {
        dlclose(handle);
        err = library + ": engine C ABI version mismatch";
        return nullptr;
    }

    char errbuf[1024]{};
    RgpotEnginePot* pot = create(config.empty() ? nullptr : config.data(),
                                 config.size(), errbuf, sizeof errbuf);
    if (pot == nullptr) {
        dlclose(handle);
        err = library + ": create failed: " + errbuf;
        return nullptr;
    }

    std::unique_ptr<NestedEngineOracle> self(new NestedEngineOracle());
    self->handle_ = handle;
    self->pot_ = pot;
    self->force_ = reinterpret_cast<void*>(force);
    self->destroy_ = reinterpret_cast<void*>(destroy);
    self->library_ = library;
    return self;
}

NestedEngineOracle::~NestedEngineOracle()
{
    if (pot_ != nullptr && destroy_ != nullptr) {
        reinterpret_cast<destroy_fn>(destroy_)(
            static_cast<RgpotEnginePot*>(pot_));
    }
    // The handle outlives the potential deliberately: the engine's own
    // teardown runs inside destroy, and unloading first would pull the
    // code out from under it.
    if (handle_ != nullptr) dlclose(handle_);
}

ActiveGP::OracleFn NestedEngineOracle::asOracle()
{
    auto* pot = static_cast<RgpotEnginePot*>(pot_);
    auto force = reinterpret_cast<force_fn>(force_);
    return [pot, force](long n_atoms, const double* positions,
                        const int* atomic_nrs, const double* box,
                        double* energy, double* forces) -> int {
        // Variance is not requested: the surrogate reports its own, and
        // an oracle's uncertainty is not what the gate is measured in.
        return force(pot, n_atoms, positions, atomic_nrs, forces, energy,
                     nullptr, box, nullptr, nullptr);
    };
}

}  // namespace pot
