// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "CutlassGemm.h"

#ifdef GPR_HAVE_CUTLASS

#include <gpulite/gpulite.hpp>

#include <dlfcn.h>

#include <array>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpr {
namespace linalg {
namespace cutlass {
namespace {

using CompiledFn = bool (*)() noexcept;
using AvailableFn = bool (*)() noexcept;
using GemmFn = int (*)(int, int, int,
                       const double*, int,
                       const double*, int,
                       double*, int,
                       char*, std::size_t) noexcept;

struct Plugin {
    void* handle = nullptr;
    CompiledFn compiled = nullptr;
    AvailableFn available = nullptr;
    GemmFn gemm_nn = nullptr;
    std::string error;
};

std::filesystem::path libraryDirectory()
{
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&libraryDirectory), &info) == 0 ||
        info.dli_fname == nullptr) {
        return {};
    }
    return std::filesystem::path(info.dli_fname).parent_path();
}

std::string& configuredPluginPath()
{
    static std::string path;
    return path;
}

std::vector<std::string> pluginCandidates()
{
    std::vector<std::string> candidates;
    if (!configuredPluginPath().empty()) {
        candidates.emplace_back(configuredPluginPath());
    }

    const std::filesystem::path lib_dir = libraryDirectory();
    if (!lib_dir.empty()) {
        candidates.emplace_back(
            (lib_dir / "libgpr_cutlass_gemm.so").string());
    }
    candidates.emplace_back("libgpr_cutlass_gemm.so");
    return candidates;
}

template <typename Fn>
Fn loadSymbol(void* handle, const char* name)
{
    void* sym = dlsym(handle, name);
    if (sym == nullptr) {
        throw std::runtime_error(std::string("missing symbol ") + name);
    }
    return reinterpret_cast<Fn>(sym);
}

Plugin loadPlugin()
{
    Plugin plugin;
    std::vector<std::string> errors;

    for (const std::string& candidate : pluginCandidates()) {
        void* handle = dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            const char* err = dlerror();
            errors.emplace_back(candidate + ": " +
                                (err != nullptr ? err : "unknown dlopen error"));
            continue;
        }

        try {
            plugin.compiled =
                loadSymbol<CompiledFn>(handle, "gpr_cutlass_compiled");
            plugin.available =
                loadSymbol<AvailableFn>(handle, "gpr_cutlass_available");
            plugin.gemm_nn =
                loadSymbol<GemmFn>(handle, "gpr_cutlass_gemm_nn");
            plugin.handle = handle;
            return plugin;
        } catch (const std::exception& exc) {
            errors.emplace_back(candidate + ": " + exc.what());
            dlclose(handle);
        }
    }

    plugin.error = "CUTLASS plugin unavailable";
    if (!errors.empty()) {
        plugin.error += " (";
        for (std::size_t i = 0; i < errors.size(); ++i) {
            if (i > 0) plugin.error += "; ";
            plugin.error += errors[i];
        }
        plugin.error += ")";
    }
    return plugin;
}

Plugin& plugin()
{
    static Plugin loaded = loadPlugin();
    return loaded;
}

int cudaDeviceCount() noexcept
{
    if (!CUDART_INSTANCE.loaded()) return 0;
    int device_count = 0;
    if (CUDART_INSTANCE.cudaGetDeviceCount(&device_count) != cudaSuccess) {
        return 0;
    }
    return device_count;
}

bool cudaRuntimeAvailable() noexcept
{
    return cudaDeviceCount() > 0;
}

}  // namespace

void setPluginPath(std::string path)
{
    configuredPluginPath() = std::move(path);
}

bool compiled() noexcept
{
    if (!cudaRuntimeAvailable()) return false;
    Plugin& p = plugin();
    return p.compiled != nullptr && p.compiled();
}

bool available() noexcept
{
    return availableForLocalRank(0, 1);
}

bool availableForLocalRank(int local_rank, int local_nprocs) noexcept
{
    if (local_rank < 0 || local_nprocs < 1) return false;
    const int device_count = cudaDeviceCount();
    if (device_count <= 0 || local_nprocs > device_count) return false;
    if (CUDART_INSTANCE.cudaSetDevice(local_rank % device_count) !=
        cudaSuccess) {
        return false;
    }
    Plugin& p = plugin();
    return p.available != nullptr && p.available();
}

EigenMatrix gemm_nn(const EigenMatrix& A, const EigenMatrix& B)
{
    if (A.cols() != B.rows()) {
        throw std::invalid_argument(
            "CUTLASS GEMM dimension mismatch: A.cols() != B.rows()");
    }

    const int m = static_cast<int>(A.rows());
    const int n = static_cast<int>(B.cols());
    const int k = static_cast<int>(A.cols());
    EigenMatrix C = EigenMatrix::Zero(m, n);
    if (m == 0 || n == 0 || k == 0) return C;

    if (!cudaRuntimeAvailable()) {
        throw std::runtime_error(
            "CUTLASS GEMM requested without a CUDA runtime/device");
    }
    Plugin& p = plugin();
    if (p.gemm_nn == nullptr) {
        throw std::runtime_error(p.error);
    }

    std::array<char, 1024> error{};
    const int status = p.gemm_nn(m, n, k,
                                 A.data(), static_cast<int>(A.outerStride()),
                                 B.data(), static_cast<int>(B.outerStride()),
                                 C.data(), static_cast<int>(C.outerStride()),
                                 error.data(), error.size());
    if (status != 0) {
        throw std::runtime_error(error.data());
    }
    return C;
}

}  // namespace cutlass
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_HAVE_CUTLASS
