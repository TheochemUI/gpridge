// SPDX-License-Identifier: MIT
#include <cstdio>

#include "gpr/covariance_functions/EnvironmentGpuApi.h"

extern "C" void foreign_environment_runtime_hook() __attribute__((weak));

extern "C" void* gpr_stdpar_environment_create_v1(char* error,
                                                  std::size_t capacity) noexcept
{
    if (foreign_environment_runtime_hook) {
        std::snprintf(error, capacity, "foreign runtime hook resolved");
        return nullptr;
    }
    static int workspace;
    return &workspace;
}

extern "C" void gpr_stdpar_environment_destroy_v1(void*) noexcept { }

extern "C" int gpr_stdpar_environment_blocks_v1(
    void*, const gpr::detail::EnvironmentPairBatch*, double*, char*,
    std::size_t) noexcept
{
    return 0;
}
