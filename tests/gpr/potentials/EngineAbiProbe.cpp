// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// A configurable engine plugin for the host loader. Each entry reads its
// behaviour from the environment at the call, so one library covers a newer
// stamp, a short caps struct, an unavailable runtime and a negative jet scale.

#define RGPOT_ENGINE_BUILD
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>

#include "gpr/potentials/rgpot_engine_c_abi.h"

struct RgpotEnginePot {
    bool cache = false;
};

namespace {

int envInt(const char* name, int fallback)
{
    const char* text = std::getenv(name);
    if (text == nullptr || text[0] == '\0') return fallback;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text) return fallback;
    return static_cast<int>(value);
}

double envDouble(const char* name, double fallback)
{
    const char* text = std::getenv(name);
    if (text == nullptr || text[0] == '\0') return fallback;
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text) return fallback;
    return value;
}

unsigned short envShort(const char* name, unsigned short fallback)
{
    return static_cast<unsigned short>(envInt(name, fallback));
}

// Writes one byte when dlclose drops the last reference. The host test for a
// resident unload policy leaves GPR_ENGINE_PROBE_UNLOAD_MARK set and expects
// this file to stay absent.
__attribute__((destructor)) void noteProbeUnload()
{
    const char* path = std::getenv("GPR_ENGINE_PROBE_UNLOAD_MARK");
    if (path == nullptr || path[0] == '\0') return;
    const int fd =
        ::open(path, O_CREAT | O_WRONLY | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) return;
    const char mark = '1';
    (void)::write(fd, &mark, 1);
    ::close(fd);
}

}  // namespace

extern "C" {

int rgpot_engine_abi_version(void)
{
    return envInt("GPR_ENGINE_PROBE_ABI_VERSION", RGPOT_ENGINE_ABI_VERSION);
}

int rgpot_engine_available(void)
{
    return envInt("GPR_ENGINE_PROBE_AVAILABLE", 1);
}

RgpotEngineAbiStamp rgpot_engine_abi_stamp(void)
{
    return {
        envShort("GPR_ENGINE_PROBE_MAJOR", RGPOT_ENGINE_ABI_VERSION),
        envShort("GPR_ENGINE_PROBE_MINOR", RGPOT_ENGINE_ABI_MINOR),
        envShort("GPR_ENGINE_PROBE_LAYOUT", RGPOT_ENGINE_ABI_LAYOUT_REVISION),
    };
}

RgpotEnginePot* rgpot_engine_create(const void*, size_t, char*, size_t)
{
    return new (std::nothrow) RgpotEnginePot();
}

void rgpot_engine_destroy(RgpotEnginePot* pot)
{
    delete pot;
}

int rgpot_engine_force(RgpotEnginePot*, long n, const double*, const int*,
                       double* forces, double* energy, double* variance,
                       const double*, rgpot_engine_coord_transform, void*)
{
    if (energy != nullptr) *energy = 0;
    if (variance != nullptr) *variance = 0;
    if (forces != nullptr) {
        for (long i = 0; i < 3 * n; ++i)
            forces[i] = 0;
    }
    return 0;
}

int rgpot_engine_caps(const RgpotEnginePot*, RgpotEngineCaps* out)
{
    if (out == nullptr || out->size < sizeof(unsigned)) {
        return RGPOT_ENGINE_ERR_INVALID;
    }
    RgpotEngineCaps full{};
    full.reentrancy = 1;
    full.batched = 1;
    full.analytic_hvp = envInt("GPR_ENGINE_PROBE_HVP", 0);
    full.jet_order = envInt("GPR_ENGINE_PROBE_JET", 2);
    const bool short_caps = envInt("GPR_ENGINE_PROBE_SHORT_CAPS", 0) != 0;
    const auto claim = static_cast<unsigned>(
        short_caps ? offsetof(RgpotEngineCaps, jet_order) : sizeof(full));
    const auto copy = std::min(out->size, claim);
    std::memcpy(out, &full, copy);
    // A host that ignores the size prefix and reads jet_order anyway sees 99
    // when the plugin claims the struct ends before that field.
    if (short_caps &&
        out->size >= offsetof(RgpotEngineCaps, jet_order) + sizeof(int)) {
        out->jet_order = 99;
    }
    out->size = claim;
    return RGPOT_ENGINE_OK;
}

int rgpot_engine_hvp(RgpotEnginePot*, long n, const double*, const int*,
                     const double*, double* hv_out, const double*)
{
    if (hv_out != nullptr && n > 0) hv_out[0] = 7.0;
    return RGPOT_ENGINE_OK;
}

int rgpot_engine_taylor_jet(RgpotEnginePot*, long, long n_atoms, const double*,
                            const int*, const double*, long, double* jet_out,
                            RgpotEngineDerivativeReport* report, const double*)
{
    if (jet_out != nullptr && n_atoms > 0) jet_out[0] = 4.0;
    if (report != nullptr) {
        report->tracked = 1;
        report->operations = 9;
        report->scale = envDouble("GPR_ENGINE_PROBE_SCALE", 1.5);
    }
    return RGPOT_ENGINE_OK;
}

int rgpot_engine_set_cache(RgpotEnginePot* pot, const char* path)
{
    if (pot == nullptr) return RGPOT_ENGINE_ERR_INVALID;
    pot->cache = path != nullptr;
    return RGPOT_ENGINE_OK;
}

int rgpot_engine_cache_counts(RgpotEnginePot* pot, uint64_t* computed,
                              uint64_t* served)
{
    if (pot == nullptr || !pot->cache) return RGPOT_ENGINE_ERR_UNSUPPORTED;
    if (computed != nullptr) *computed = 3;
    if (served != nullptr) *served = 1;
    return RGPOT_ENGINE_OK;
}

int rgpot_engine_unload_policy(void)
{
    return envInt("GPR_ENGINE_PROBE_UNLOAD", RGPOT_ENGINE_UNLOAD_RESIDENT);
}

}  // extern "C"
