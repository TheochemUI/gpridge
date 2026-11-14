// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include "EnvironmentKernelWork.h"

// These host entry points own device resources. Device algorithms invoke
// concrete work-item types directly; no host function pointer reaches a GPU.
extern "C" {
void* gpr_stdpar_environment_create_v1(char* error,
                                       std::size_t capacity) noexcept;
void gpr_stdpar_environment_destroy_v1(void* workspace) noexcept;
int gpr_stdpar_environment_blocks_v1(
    void* workspace, const gpr::detail::EnvironmentPairBatch* batch,
    double* blocks, char* error, std::size_t capacity) noexcept;
}
