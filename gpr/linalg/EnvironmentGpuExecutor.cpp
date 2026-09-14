// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#include "EnvironmentGpuExecutor.h"

#include <dlfcn.h>

#include <limits>
#include <mutex>
#include <stdexcept>

#include "../covariance_functions/EnvironmentGpuApi.h"

namespace gpr::linalg {
namespace {
std::mutex default_mutex;
std::shared_ptr<const EnvironmentGpuExecutor> default_executor;
}  // namespace

struct EnvironmentGpuExecutor::Impl {
    using Destroy = decltype(&gpr_stdpar_environment_destroy_v1);
    using Assemble = decltype(&gpr_stdpar_environment_blocks_v1);
    void* library = nullptr;
    void* workspace = nullptr;
    Destroy destroy = nullptr;
    Assemble assemble = nullptr;

    ~Impl()
    {
        if (workspace) destroy(workspace);
        if (library) dlclose(library);
    }
};

EnvironmentGpuExecutor::EnvironmentGpuExecutor(const std::string& library)
    : implementation_(std::make_unique<Impl>())
{
    auto& state = *implementation_;
    // A device runtime's optional weak hooks must not resolve to symbols
    // exported by the oracle's runtime. The boundary carries plain data and
    // opaque handles; all C++ allocation and exceptions stay in their owner.
#ifdef __GLIBC__
    state.library =
        dlmopen(LM_ID_NEWLM, library.c_str(), RTLD_NOW | RTLD_LOCAL);
#else
    throw std::runtime_error(
        "environment GPU libraries require isolated ELF namespaces");
#endif
    if (!state.library) throw std::runtime_error(dlerror());
    const auto create =
        reinterpret_cast<decltype(&gpr_stdpar_environment_create_v1)>(
            dlsym(state.library, "gpr_stdpar_environment_create_v1"));
    state.destroy = reinterpret_cast<Impl::Destroy>(
        dlsym(state.library, "gpr_stdpar_environment_destroy_v1"));
    state.assemble = reinterpret_cast<Impl::Assemble>(
        dlsym(state.library, "gpr_stdpar_environment_blocks_v1"));
    if (!create || !state.destroy || !state.assemble)
        throw std::runtime_error("incompatible environment GPU library");
    char error[1024]{};
    state.workspace = create(error, sizeof(error));
    if (!state.workspace) throw std::runtime_error(error);
}

EnvironmentGpuExecutor::~EnvironmentGpuExecutor() = default;

void EnvironmentGpuExecutor::assemble(const detail::EnvironmentPairBatch& batch,
                                      std::span<double> output) const
{
    if (batch.channel_count <= 0 || batch.left.dimensions <= 0 ||
        batch.right.dimensions <= 0)
        throw std::invalid_argument("invalid environment output dimensions");
    std::size_t required = batch.pair_count;
    for (const std::size_t extent: {std::size_t(batch.channel_count),
                                    std::size_t(batch.left.dimensions) + 1,
                                    std::size_t(batch.right.dimensions) + 1}) {
        if (required > std::numeric_limits<std::size_t>::max() / extent)
            throw std::length_error("environment output dimensions overflow");
        required *= extent;
    }
    if (output.size() != required)
        throw std::invalid_argument("environment output size differs");
    char error[1024]{};
    if (implementation_->assemble(implementation_->workspace, &batch,
                                  output.data(), error, sizeof(error)))
        throw std::runtime_error(error);
}

void configureEnvironmentGpu(const std::string& library)
{
    auto executor =
        library.empty()
            ? nullptr
            : std::make_shared<const EnvironmentGpuExecutor>(library);
    std::lock_guard guard(default_mutex);
    default_executor = std::move(executor);
}

std::shared_ptr<const EnvironmentGpuExecutor> configuredEnvironmentGpu()
{
    std::lock_guard guard(default_mutex);
    return default_executor;
}
}  // namespace gpr::linalg
