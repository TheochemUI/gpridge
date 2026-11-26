// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The four symbols a host has always required, and nothing added since the
// stamp existed. No rgpot_engine_abi_stamp and no rgpot_engine_available.

#define RGPOT_ENGINE_BUILD
#include <new>

#include "gpr/potentials/rgpot_engine_c_abi.h"

struct RgpotEnginePot { };

extern "C" {

int rgpot_engine_abi_version(void)
{
    return RGPOT_ENGINE_ABI_VERSION;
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
                       double* forces, double* energy, double*, const double*,
                       rgpot_engine_coord_transform, void*)
{
    if (energy != nullptr) *energy = 0;
    if (forces != nullptr && n > 0) forces[0] = 0;
    return RGPOT_ENGINE_OK;
}

}  // extern "C"
