// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdio>
#include <cstdlib>

#include "gpr/capi/gpr_optim_c.h"

namespace {
void writeMarker(const char* text)
{
    const char* path = std::getenv("GPR_TEST_CAPI_SHUTDOWN_MARKER");
    if (!path) return;
    if (FILE* file = std::fopen(path, "w")) {
        std::fputs(text, file);
        std::fclose(file);
    }
}

void probeCapiAtExit()
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(1);
    if (!atoms) {
        writeMarker("create failed\n");
        return;
    }
    gpr_atoms_destroy(atoms);
    if (gpr_last_status() != GPR_SUCCESS) {
        writeMarker("destroy status stale\n");
        return;
    }
    writeMarker("ok\n");
}

__attribute__((constructor)) void registerProbe()
{
    std::atexit(probeCapiAtExit);
}
}  // namespace
