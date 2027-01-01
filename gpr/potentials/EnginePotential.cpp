// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "EnginePotential.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "rgpot_engine_c_abi.h"

namespace pot {

namespace {

struct ScopedOracleThreads {
#if defined(_OPENMP)
    int saved_omp = 1;
    bool changed = false;
    explicit ScopedOracleThreads(int target) : saved_omp(omp_get_max_threads())
    {
        if (saved_omp != target) {
            omp_set_num_threads(target);
            changed = true;
        }
    }
    ~ScopedOracleThreads()
    {
        if (changed) omp_set_num_threads(saved_omp);
    }
    ScopedOracleThreads(const ScopedOracleThreads&) = delete;
    ScopedOracleThreads& operator=(const ScopedOracleThreads&) = delete;
#else
    explicit ScopedOracleThreads(int) { }
#endif
};

using create_fn = RgpotEnginePot* (*)(const void*, std::size_t, char*,
                                      std::size_t);
using destroy_fn = void (*)(RgpotEnginePot*);
using force_fn = int (*)(RgpotEnginePot*, long, const double*, const int*,
                         double*, double*, double*, const double*,
                         rgpot_engine_coord_transform, void*);
using batch_fn = int (*)(RgpotEnginePot*, long, long, const double*, const int*,
                         double*, double*, double*, const double*,
                         rgpot_engine_coord_transform, void*);
using set_callbacks_fn = int (*)(RgpotEnginePot*, const RgpotEngineCallbacks*);
using hessian_checked_fn = int (*)(RgpotEnginePot*, long, const double*,
                                   std::size_t, const int*, double*,
                                   std::size_t, const double*);
using hessian_action_checked_fn = int (*)(RgpotEnginePot*, long, const double*,
                                          std::size_t, const int*,
                                          const double*, std::size_t, double*,
                                          std::size_t, const double*,
                                          unsigned long long*, double*);
using prediction_supported_checked_fn = int (*)(RgpotEnginePot*, long,
                                                const double*, std::size_t,
                                                const int*, const double*,
                                                int*);
using gpr_stats_fn = int (*)(const RgpotEnginePot*, RgpotEngineGprStats*);
using last_error_fn = std::size_t (*)(const RgpotEnginePot*, char*,
                                      std::size_t);
using state_fn = unsigned long long (*)(const RgpotEnginePot*);
using hint_fn = int (*)(RgpotEnginePot*, const void*, std::size_t, char*,
                        std::size_t);
using set_num_threads_fn = int (*)(RgpotEnginePot*, int, int);
using caps_fn = int (*)(const RgpotEnginePot*, RgpotEngineCaps*);
using hvp_fn = int (*)(RgpotEnginePot*, long, const double*, const int*,
                       const double*, double*, const double*);
using taylor_fn = int (*)(RgpotEnginePot*, long, long, const double*,
                          const int*, const double*, long, double*,
                          RgpotEngineDerivativeReport*, const double*);
using set_cache_fn = int (*)(RgpotEnginePot*, const char*);
using cache_counts_fn = int (*)(RgpotEnginePot*, std::uint64_t*,
                                std::uint64_t*);
using unload_fn = int (*)();
using stamp_fn = RgpotEngineAbiStamp (*)();
using available_fn = int (*)();

std::string formatStamp(unsigned short major, unsigned short minor,
                        unsigned short layout)
{
    return std::to_string(major) + "." + std::to_string(minor) + " (layout " +
           std::to_string(layout) + ")";
}

std::string formatStamp(const RgpotEngineAbiStamp& stamp)
{
    return formatStamp(stamp.abi_major, stamp.abi_minor, stamp.layout_revision);
}

bool stampServesHost(const RgpotEngineAbiStamp& stamp)
{
    return stamp.abi_major == RGPOT_ENGINE_ABI_VERSION &&
           stamp.layout_revision == RGPOT_ENGINE_ABI_LAYOUT_REVISION &&
           stamp.abi_minor <= RGPOT_ENGINE_ABI_MINOR;
}

// Index of the first non-finite value, or size_t(-1) when every value is
// finite. The index is not narrowed to int: a coordinate past INT_MAX is
// still a failure.
std::size_t firstNonFinite(const double* values, std::size_t count)
{
    if (values == nullptr) return static_cast<std::size_t>(-1);
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) return i;
    }
    return static_cast<std::size_t>(-1);
}

bool rangesOverlap(const void* left, std::size_t left_bytes, const void* right,
                   std::size_t right_bytes)
{
    if (left == nullptr || right == nullptr || left_bytes == 0 ||
        right_bytes == 0) {
        return false;
    }
    const auto a = reinterpret_cast<std::uintptr_t>(left);
    const auto b = reinterpret_cast<std::uintptr_t>(right);
    // A length that walks off the top of the address space is treated as
    // overlap so the caller rejects it instead of forming an overflowing
    // pointer.
    if (left_bytes > std::numeric_limits<std::uintptr_t>::max() - a ||
        right_bytes > std::numeric_limits<std::uintptr_t>::max() - b) {
        return true;
    }
    return a < b + right_bytes && b < a + left_bytes;
}

bool rangesOverlap(const void* left, const void* right, std::size_t bytes)
{
    return rangesOverlap(left, bytes, right, bytes);
}

bool mulSizes(std::size_t a, std::size_t b, std::size_t& out)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) return false;
    out = a * b;
    return true;
}

// n_coord is 3 * n_atoms. Rejects a negative count and a product that does
// not fit in size_t, including the following conversion to bytes.
bool coordCount(long n_atoms, std::size_t& n_coord)
{
    if (n_atoms < 0) return false;
    if (n_atoms == 0) {
        n_coord = 0;
        return true;
    }
    if (static_cast<std::size_t>(n_atoms) >
        std::numeric_limits<std::size_t>::max() / 3) {
        return false;
    }
    n_coord = static_cast<std::size_t>(n_atoms) * 3;
    return true;
}

bool coordBytes(long n_atoms, std::size_t& n_coord, std::size_t& bytes)
{
    return coordCount(n_atoms, n_coord) &&
           mulSizes(n_coord, sizeof(double), bytes);
}

bool batchCoordCount(long n_systems, long n_atoms, std::size_t& n_coord)
{
    std::size_t per = 0;
    if (n_systems < 0 || !coordCount(n_atoms, per)) return false;
    return mulSizes(static_cast<std::size_t>(n_systems), per, n_coord);
}

bool sizeFits(long n_atoms)
{
    std::size_t n_coord = 0;
    std::size_t bytes = 0;
    return coordBytes(n_atoms, n_coord, bytes);
}

bool batchFits(long n_systems, long n_atoms)
{
    std::size_t n_coord = 0;
    if (!batchCoordCount(n_systems, n_atoms, n_coord)) return false;
    std::size_t bytes = 0;
    if (!mulSizes(n_coord, sizeof(double), bytes)) return false;
    if (n_systems == 0) return true;
    std::size_t box_elems = 0;
    if (!mulSizes(static_cast<std::size_t>(n_systems),
                  static_cast<std::size_t>(9), box_elems)) {
        return false;
    }
    std::size_t box_bytes = 0;
    return mulSizes(box_elems, sizeof(double), box_bytes);
}

template <typename Fn>
int callPluginInt(Fn&& fn, bool& dead)
{
    try {
        const int status = fn();
        if (status < 0) dead = true;
        return status;
    } catch (...) {
        dead = true;
        throw;
    }
}

template <typename Fn>
auto invokeAbi(Fn&& fn, const std::string& library, const char* symbol,
               std::string& err, bool& threw) -> decltype(fn())
{
    using Result = decltype(fn());
    threw = false;
    try {
        return fn();
    } catch (const std::exception& ex) {
        err = library + ": " + symbol + " threw: " + ex.what();
    } catch (...) {
        err = library + ": " + symbol + " threw";
    }
    threw = true;
    return Result{};
}

// RTLD_NODELETE keeps the mapping after dlclose, which is what a torch
// runtime needs (process-wide state) without leaking a dlopen refcount on
// every EnginePotential::open.
bool loadPinned(const std::string& path, std::string& err)
{
#ifdef RTLD_NODELETE
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
#else
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    if (handle == nullptr) {
        const char* reason = dlerror();
        err = reason != nullptr ? reason : "unknown";
        return false;
    }
#ifdef RTLD_NODELETE
    dlclose(handle);
#endif
    return true;
}

// Owns the dl handle until EnginePotential takes it. Before create() returns
// an instance, destruction always dlcloses. After that, destruction follows
// the same unload policy as ~EnginePotential.
struct LoadedEngine {
    void* handle = nullptr;
    RgpotEnginePot* pot = nullptr;
    destroy_fn destroy = nullptr;
    unload_fn unload = nullptr;
    unsigned short minor = 0;
    bool instance_live = false;

    LoadedEngine() = default;
    LoadedEngine(const LoadedEngine&) = delete;
    LoadedEngine& operator=(const LoadedEngine&) = delete;

    ~LoadedEngine() noexcept
    {
        reset();
    }

    void release() noexcept
    {
        handle = nullptr;
        pot = nullptr;
        destroy = nullptr;
        unload = nullptr;
        instance_live = false;
    }

    void reset() noexcept
    {
        if (pot != nullptr && destroy != nullptr) {
            try {
                destroy(pot);
            } catch (...) {
                pot = nullptr;
                handle = nullptr;
                return;
            }
        }
        pot = nullptr;
        if (handle == nullptr) return;
        bool safe = !instance_live;
        if (instance_live && minor >= 7 && unload != nullptr) {
            try {
                safe = unload() == RGPOT_ENGINE_UNLOAD_SAFE;
            } catch (...) {
                safe = false;
            }
        }
        if (safe) dlclose(handle);
        handle = nullptr;
    }
};

/// Directory of the libtorch_cpu the loader brought in with @p handle,
/// or empty when the engine does not use torch.
std::string torchLibraryDirectory(void* handle)
{
    // An explicit handle limits symbol lookup to the engine and its
    // dependencies. The AOTI C shim identifies the defining Torch library
    // without traversing other engines loaded into the same namespace.
    const void* marker = dlsym(handle, "aoti_torch_device_type_cpu");
    Dl_info info{};
    if (marker == nullptr || dladdr(marker, &info) == 0 ||
        info.dli_fname == nullptr) {
        return {};
    }
    const std::string name(info.dli_fname);
    const std::string tail = "/libtorch_cpu.so";
    if (name.size() > tail.size() &&
        name.compare(name.size() - tail.size(), tail.size(), tail) == 0) {
        return name.substr(0, name.size() - tail.size() + 1);
    }
    return {};
}

std::string describeStatus(const std::string& library, int status)
{
    if (status == RGPOT_ENGINE_ERR_LOCK) {
        return library +
               ": acquiring an engine or handle lock failed (status " +
               std::to_string(status) + ")";
    }
    return library + ": engine evaluation " +
           (status < 0 ? "failed fatally" : "failed at this input") +
           " (status " + std::to_string(status) + ")";
}

double validatedForceVariance(const std::string& library, double variance)
{
    if (!std::isfinite(variance) || variance < 0.0) {
        throw std::domain_error(library +
                                ": engine reported an invalid force variance");
    }
    return variance;
}

}  // namespace

EngineError::EngineError(std::string library, int status,
                         const std::string& what)
    : std::runtime_error(what), library_(std::move(library)), status_(status)
{
}

std::unique_ptr<EnginePotential> EnginePotential::open(
    const std::string& library, const std::vector<unsigned char>& config,
    std::string& err, bool torch_cuda, int oracle_threads)
{
    if (oracle_threads < 1) {
        err = "engine oracle thread count must be at least 1";
        return nullptr;
    }
    if (library.empty()) {
        err = "no engine library for this oracle";
        return nullptr;
    }
    // If libgomp is not yet loaded, default to passive waiting so its worker
    // pool does not busy-spin and starve an engine's OpenBLAS threads on
    // pinned CPU allocations. When libgomp was already initialized without a
    // passive policy, clamp the engine's RTLD_LOCAL OpenBLAS pool to one
    // thread to avoid active-spin livelock.
    static std::mutex open_env_mutex;
    bool gomp_already_active = false;
    {
        const std::lock_guard<std::mutex> lock(open_env_mutex);
        void* existing_gomp = dlopen("libgomp.so.1", RTLD_NOLOAD | RTLD_LAZY);
        if (existing_gomp != nullptr) {
            dlclose(existing_gomp);
            const char* spin = std::getenv("GOMP_SPINCOUNT");
            const char* wait = std::getenv("OMP_WAIT_POLICY");
            const bool has_zero_spin =
                spin != nullptr && std::strcmp(spin, "0") == 0;
            const bool has_passive_wait =
                wait != nullptr && (std::strcmp(wait, "PASSIVE") == 0 ||
                                    std::strcmp(wait, "passive") == 0);
            gomp_already_active = !has_zero_spin && !has_passive_wait;
        } else {
            setenv("GOMP_SPINCOUNT", "0", /*overwrite=*/0);
            setenv("OMP_WAIT_POLICY", "PASSIVE", /*overwrite=*/0);
        }
    }
    // RTLD_LOCAL, unlike the host's RTLD_GLOBAL: two engines may link
    // different builds of the same backend, and promoting one's symbols to
    // global would let it answer the other's calls.
    LoadedEngine guard;
    guard.handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (guard.handle == nullptr) {
        const char* e = dlerror();
        err = "dlopen " + library + ": " + (e != nullptr ? e : "unknown");
        return nullptr;
    }
    if (gomp_already_active) {
        dlerror();
        auto set_blas_threads = reinterpret_cast<void (*)(int)>(
            dlsym(guard.handle, "openblas_set_num_threads"));
        if (set_blas_threads != nullptr) {
            set_blas_threads(1);
        }
    }

    auto abi = reinterpret_cast<int (*)()>(
        dlsym(guard.handle, "rgpot_engine_abi_version"));
    auto create =
        reinterpret_cast<create_fn>(dlsym(guard.handle, "rgpot_engine_create"));
    auto destroy = reinterpret_cast<destroy_fn>(
        dlsym(guard.handle, "rgpot_engine_destroy"));
    auto force =
        reinterpret_cast<force_fn>(dlsym(guard.handle, "rgpot_engine_force"));
    if (abi == nullptr || create == nullptr || destroy == nullptr ||
        force == nullptr) {
        err = library + ": engine C ABI incomplete";
        return nullptr;
    }
    bool threw = false;
    const int version = invokeAbi([&] { return abi(); }, library,
                                  "rgpot_engine_abi_version", err, threw);
    if (threw) return nullptr;
    if (version != RGPOT_ENGINE_ABI_VERSION) {
        err = library + ": engine C ABI version " + std::to_string(version) +
              " does not match the host's " +
              std::to_string(RGPOT_ENGINE_ABI_VERSION);
        return nullptr;
    }

    // Minor 11 is the pinned header. A plugin serves this host when the
    // major and the layout revision match and its minor is at most that.
    // The optional symbols added since minor 0 (cache, unload, the jet and
    // its caps field) are absent on an older plugin. A library without
    // rgpot_engine_abi_stamp is that minor 0, layout 1 case.
    RgpotEngineAbiStamp stamp{1, 0, 1};
    dlerror();
    auto stamp_of = reinterpret_cast<stamp_fn>(
        dlsym(guard.handle, "rgpot_engine_abi_stamp"));
    if (stamp_of != nullptr) {
        const RgpotEngineAbiStamp loaded =
            invokeAbi([&] { return stamp_of(); }, library,
                      "rgpot_engine_abi_stamp", err, threw);
        if (threw) return nullptr;
        stamp = loaded;
    }
    if (!stampServesHost(stamp)) {
        err =
            library + ": engine ABI stamp " + formatStamp(stamp) +
            " cannot serve host stamp " +
            formatStamp(
                static_cast<unsigned short>(RGPOT_ENGINE_ABI_VERSION),
                static_cast<unsigned short>(RGPOT_ENGINE_ABI_MINOR),
                static_cast<unsigned short>(RGPOT_ENGINE_ABI_LAYOUT_REVISION));
        return nullptr;
    }

    // rgpot_engine_available is optional. An engine that does not export it
    // is available; an export that returns zero is refused before create.
    dlerror();
    auto available = reinterpret_cast<available_fn>(
        dlsym(guard.handle, "rgpot_engine_available"));
    if (available != nullptr) {
        const int ready = invokeAbi([&] { return available(); }, library,
                                    "rgpot_engine_available", err, threw);
        if (threw) return nullptr;
        if (ready == 0) {
            err = library +
                  ": rgpot_engine_available reported that the engine is "
                  "unavailable";
            return nullptr;
        }
    }

    // An AOTI package's compiled model needs libtorch.so. An engine may link
    // only libtorch_cpu and libc10, and a model whose own run path names the
    // environment it was exported in does not search the driver's run paths,
    // so libtorch.so is loaded here from beside the engine's libtorch_cpu; the
    // model's dependency then resolves to it by name. Torch keeps process-wide
    // state, so the mapping is pinned with RTLD_NODELETE and the dl handle is
    // closed to keep the link-map refcount from growing on every open.
    const std::string torch_dir = torchLibraryDirectory(guard.handle);
    if (!torch_dir.empty()) {
        const std::string torch_library = torch_dir + "libtorch.so";
        if (::access(torch_library.c_str(), F_OK) == 0) {
            std::string loader_error;
            if (!loadPinned(torch_library, loader_error)) {
                err = "dlopen " + torch_library + ": " + loader_error;
                return nullptr;
            }
        }
    }

    if (torch_cuda) {
        // libtorch_cuda registers the CUDA device hooks with the
        // libtorch_cpu already loaded for the engine; the loader resolves
        // its libtorch_cpu dependency to that same instance.
        if (torch_dir.empty()) {
            err = library +
                  ": a CUDA device was requested but the engine loads no "
                  "libtorch_cpu";
            return nullptr;
        }
        const std::string cuda_library = torch_dir + "libtorch_cuda.so";
        std::string loader_error;
        if (!loadPinned(cuda_library, loader_error)) {
            err = "dlopen " + cuda_library + ": " + loader_error +
                  " (a CUDA device needs the CUDA build of torch next to "
                  "the engine's libtorch_cpu)";
            return nullptr;
        }
    }

    dlerror();
    auto unload = reinterpret_cast<unload_fn>(
        dlsym(guard.handle, "rgpot_engine_unload_policy"));
    guard.destroy = destroy;
    guard.minor = stamp.abi_minor;
    guard.unload = stamp.abi_minor >= 7 ? unload : nullptr;

    char errbuf[1024]{};
    RgpotEnginePot* pot = invokeAbi(
        [&] {
            return create(config.empty() ? nullptr : config.data(),
                          config.size(), errbuf, sizeof errbuf);
        },
        library, "rgpot_engine_create", err, threw);
    if (threw) return nullptr;
    errbuf[sizeof errbuf - 1] = '\0';
    if (pot == nullptr) {
        err = library + ": create failed: " + errbuf;
        return nullptr;
    }
    guard.pot = pot;
    guard.instance_live = true;

    std::unique_ptr<EnginePotential> self;
    try {
        self.reset(new EnginePotential());
        void* handle = guard.handle;
        self->handle_ = handle;
        self->pot_ = guard.pot;
        guard.release();
        self->force_ = reinterpret_cast<void*>(force);
        self->batch_ = dlsym(handle, "rgpot_engine_force_batch");
        self->set_callbacks_ = dlsym(handle, "rgpot_engine_set_callbacks");
        self->hessian_checked_ = dlsym(handle, "rgpot_engine_hessian_checked");
        self->hessian_action_checked_ =
            dlsym(handle, "rgpot_engine_hessian_action_checked");
        self->prediction_supported_checked_ =
            dlsym(handle, "rgpot_engine_prediction_supported_checked");
        self->gpr_stats_ = dlsym(handle, "rgpot_engine_gpr_stats");
        // Pinned with RTLD_NODELETE above. Not an owning handle.
        self->torch_cuda_ = nullptr;
        self->destroy_ = reinterpret_cast<void*>(destroy);
        self->model_state_ = dlsym(handle, "rgpot_engine_model_state");
        self->hint_ = dlsym(handle, "rgpot_engine_hint");
        self->set_num_threads_ = dlsym(handle, "rgpot_engine_set_num_threads");
        self->caps_ = dlsym(handle, "rgpot_engine_caps");
        self->hvp_ = dlsym(handle, "rgpot_engine_hvp");
        self->taylor_jet_ = dlsym(handle, "rgpot_engine_taylor_jet");
        self->set_cache_ = dlsym(handle, "rgpot_engine_set_cache");
        self->cache_counts_ = dlsym(handle, "rgpot_engine_cache_counts");
        self->unload_policy_ = reinterpret_cast<void*>(unload);
        self->last_error_ = dlsym(handle, "rgpot_engine_last_error");
        self->stamp_ = {stamp.abi_major, stamp.abi_minor,
                        stamp.layout_revision};
        self->abi_version_ = version;
        self->oracle_threads_ = oracle_threads;
        self->library_ = library;
        self->resolved_path_ = library;
        Dl_info engine_info{};
        if (dladdr(self->force_, &engine_info) != 0 &&
            engine_info.dli_fname != nullptr &&
            engine_info.dli_fname[0] != '\0') {
            self->resolved_path_ = engine_info.dli_fname;
        }
        self->setThreadCount(oracle_threads);
    } catch (const std::exception& ex) {
        err = library + ": " + ex.what();
        return nullptr;
    } catch (...) {
        err = library + ": engine setup threw";
        return nullptr;
    }
    return self;
}

void EnginePotential::setThreadCount(int threads)
{
    if (threads < 1)
        throw std::invalid_argument(
            "engine oracle thread count must be at least 1");
    if (set_num_threads_ != nullptr) {
        int status = 0;
        try {
            status = reinterpret_cast<set_num_threads_fn>(set_num_threads_)(
                static_cast<RgpotEnginePot*>(pot_), threads, 1);
        } catch (...) {
            dead_ = true;
            throw;
        }
        // Status 3 is the documented "no tensor runtime" response. The
        // OpenMP scope still controls a classical engine. A negative status
        // means the handle is unusable.
        if (status < 0) dead_ = true;
        if (status != 0 && status != 3)
            throw std::runtime_error(
                "engine rejected its explicit thread count");
    }
    oracle_threads_ = threads;
}

EnginePotential::~EnginePotential()
{
    // The destructor is noexcept. A throw from the plugin would terminate,
    // so destroy and the unload query are caught here. A throwing destroy
    // may still be on the plugin's own threads; leave the mapping in place.
    if (pot_ != nullptr && destroy_ != nullptr) {
        try {
            reinterpret_cast<destroy_fn>(destroy_)(
                static_cast<RgpotEnginePot*>(pot_));
        } catch (...) {
            pot_ = nullptr;
            return;
        }
    }
    pot_ = nullptr;
    if (handle_ == nullptr) return;
    bool safe = false;
    try {
        safe = unloadSafe();
    } catch (...) {
        safe = false;
    }
    // The handle outlives the potential deliberately: the engine's own
    // teardown runs inside destroy, and unloading first would pull the code
    // out from under it. Minor 7 then keeps the library mapped unless
    // unloadSafe() reports RGPOT_ENGINE_UNLOAD_SAFE.
    if (safe) dlclose(handle_);
    handle_ = nullptr;
}

int EnginePotential::force(long n_atoms, const double* positions,
                           const int* atomic_nrs, const double* box,
                           double* forces, double* energy, double* variance)
{
    if (dead_) return -1;
    if (!sizeFits(n_atoms)) return RGPOT_ENGINE_ERR_INVALID;
    ScopedOracleThreads oracle_threads(oracle_threads_);
    return callPluginInt(
        [&] {
            return reinterpret_cast<force_fn>(force_)(
                static_cast<RgpotEnginePot*>(pot_), n_atoms, positions,
                atomic_nrs, forces, energy, variance, box, nullptr, nullptr);
        },
        dead_);
}

int EnginePotential::forceBatch(long n_systems, long n_atoms,
                                const double* positions, const int* atomic_nrs,
                                const double* boxes, double* forces,
                                double* energies, double* variances)
{
    if (batch_ == nullptr) return -1;
    if (dead_) return -1;
    if (!batchFits(n_systems, n_atoms)) return RGPOT_ENGINE_ERR_INVALID;
    ScopedOracleThreads oracle_threads(oracle_threads_);
    return callPluginInt(
        [&] {
            return reinterpret_cast<batch_fn>(batch_)(
                static_cast<RgpotEnginePot*>(pot_), n_systems, n_atoms,
                positions, atomic_nrs, forces, energies, variances, boxes,
                nullptr, nullptr);
        },
        dead_);
}

int EnginePotential::setCallbacks(const RgpotEngineCallbacks& callbacks)
{
    if (set_callbacks_ == nullptr || dead_) return -1;
    ScopedOracleThreads oracle_threads(oracle_threads_);
    return callPluginInt(
        [&] {
            return reinterpret_cast<set_callbacks_fn>(set_callbacks_)(
                static_cast<RgpotEnginePot*>(pot_), &callbacks);
        },
        dead_);
}

int EnginePotential::hessianChecked(long n_atoms, const double* positions,
                                    std::size_t positions_len,
                                    const int* atomic_nrs, double* hessian_out,
                                    std::size_t hessian_len, const double* box)
{
    if (hessian_checked_ == nullptr) return RGPOT_ENGINE_ERR_UNSUPPORTED;
    if (dead_) return -1;
    if (!sizeFits(n_atoms)) return RGPOT_ENGINE_ERR_INVALID;
    ScopedOracleThreads oracle_threads(oracle_threads_);
    return callPluginInt(
        [&] {
            return reinterpret_cast<hessian_checked_fn>(hessian_checked_)(
                static_cast<RgpotEnginePot*>(pot_), n_atoms, positions,
                positions_len, atomic_nrs, hessian_out, hessian_len, box);
        },
        dead_);
}

int EnginePotential::hessianActionChecked(
    long n_atoms, const double* positions, std::size_t positions_len,
    const int* atomic_nrs, const double* direction, std::size_t direction_len,
    double* hv_out, std::size_t hv_len, const double* box,
    unsigned long long* ops_out, double* scale_out)
{
    if (hessian_action_checked_ == nullptr) return RGPOT_ENGINE_ERR_UNSUPPORTED;
    if (dead_) return -1;
    if (!sizeFits(n_atoms)) return RGPOT_ENGINE_ERR_INVALID;
    ScopedOracleThreads oracle_threads(oracle_threads_);
    return callPluginInt(
        [&] {
            return reinterpret_cast<hessian_action_checked_fn>(
                hessian_action_checked_)(
                static_cast<RgpotEnginePot*>(pot_), n_atoms, positions,
                positions_len, atomic_nrs, direction, direction_len, hv_out,
                hv_len, box, ops_out, scale_out);
        },
        dead_);
}

int EnginePotential::predictionSupportedChecked(
    long n_atoms, const double* positions, std::size_t positions_len,
    const int* atomic_nrs, const double* box, int* supported_out)
{
    if (prediction_supported_checked_ == nullptr)
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    if (dead_) return -1;
    if (!sizeFits(n_atoms)) return RGPOT_ENGINE_ERR_INVALID;
    ScopedOracleThreads oracle_threads(oracle_threads_);
    return callPluginInt(
        [&] {
            return reinterpret_cast<prediction_supported_checked_fn>(
                prediction_supported_checked_)(
                static_cast<RgpotEnginePot*>(pot_), n_atoms, positions,
                positions_len, atomic_nrs, box, supported_out);
        },
        dead_);
}

int EnginePotential::gprStats(RgpotEngineGprStats& stats_out) const
{
    // force_batch returns -1 for a null energy buffer and that marks the
    // handle dead. The residual session is unchanged, and stats stay readable.
    if (gpr_stats_ == nullptr) return RGPOT_ENGINE_ERR_UNSUPPORTED;
    stats_out.struct_size = sizeof(RgpotEngineGprStats);
    ScopedOracleThreads oracle_threads(oracle_threads_);
    return callPluginInt(
        [&] {
            return reinterpret_cast<gpr_stats_fn>(gpr_stats_)(
                static_cast<const RgpotEnginePot*>(pot_), &stats_out);
        },
        dead_);
}

unsigned long long EnginePotential::modelState() const
{
    if (model_state_ == nullptr) return 0;
    try {
        ScopedOracleThreads oracle_threads(oracle_threads_);
        return reinterpret_cast<state_fn>(model_state_)(
            static_cast<const RgpotEnginePot*>(pot_));
    } catch (...) {
        dead_ = true;
        throw;
    }
}

int EnginePotential::hint(const std::vector<unsigned char>& message,
                          std::string& err)
{
    if (hint_ == nullptr) {
        err = library_ + ": engine exports no hint entry point";
        return -1;
    }
    if (dead_) {
        err = library_ + ": engine handle is unusable";
        return -1;
    }
    char errbuf[1024]{};
    ScopedOracleThreads oracle_threads(oracle_threads_);
    const int status = callPluginInt(
        [&] {
            return reinterpret_cast<hint_fn>(hint_)(
                static_cast<RgpotEnginePot*>(pot_),
                message.empty() ? nullptr : message.data(), message.size(),
                errbuf, sizeof errbuf);
        },
        dead_);
    errbuf[sizeof errbuf - 1] = '\0';
    if (status != 0) err = library_ + ": hint rejected: " + errbuf;
    return status;
}

int EnginePotential::noteCall(int status, const char* operation,
                              std::string& err)
{
    if (status < 0) dead_ = true;
    if (status == 0) return 0;
    err = library_ + ": " + operation + " failed";
    const std::string detail = lastError();
    if (!detail.empty())
        err += ": " + detail;
    else
        err += " (status " + std::to_string(status) + ")";
    return status;
}

int EnginePotential::caps(EngineCaps& out, std::string& err)
{
    out = {};
    if (dead_) {
        err = library_ + ": engine handle is unusable";
        return -1;
    }
    if (caps_ == nullptr) {
        err = library_ + ": rgpot_engine_caps is not exported";
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    RgpotEngineCaps raw{};
    raw.size = sizeof(raw);
    ScopedOracleThreads oracle_threads(oracle_threads_);
    const int status = callPluginInt(
        [&] {
            return reinterpret_cast<caps_fn>(caps_)(
                static_cast<const RgpotEnginePot*>(pot_), &raw);
        },
        dead_);
    if (status != 0) return noteCall(status, "rgpot_engine_caps", err);
    const std::size_t written = raw.size;
    auto take = [&](std::size_t end, int value) {
        return written >= end ? value : 0;
    };
    auto endOf = [](std::size_t offset) { return offset + sizeof(int); };
    out.reentrancy =
        take(endOf(offsetof(RgpotEngineCaps, reentrancy)), raw.reentrancy);
    out.per_image_instances =
        take(endOf(offsetof(RgpotEngineCaps, per_image_instances)),
             raw.per_image_instances);
    out.batched = take(endOf(offsetof(RgpotEngineCaps, batched)), raw.batched);
    out.periodic =
        take(endOf(offsetof(RgpotEngineCaps, periodic)), raw.periodic);
    out.stress = take(endOf(offsetof(RgpotEngineCaps, stress)), raw.stress);
    out.group_collective =
        take(endOf(offsetof(RgpotEngineCaps, group_collective)),
             raw.group_collective);
    out.orbital_selection =
        take(endOf(offsetof(RgpotEngineCaps, orbital_selection)),
             raw.orbital_selection);
    out.orbital_copy =
        take(endOf(offsetof(RgpotEngineCaps, orbital_copy)), raw.orbital_copy);
    out.analytic_hvp =
        take(endOf(offsetof(RgpotEngineCaps, analytic_hvp)), raw.analytic_hvp);
    out.jet_order =
        take(endOf(offsetof(RgpotEngineCaps, jet_order)), raw.jet_order);
    return RGPOT_ENGINE_OK;
}

int EnginePotential::hvp(long n_atoms, const double* positions,
                         const int* atomic_nrs, const double* direction,
                         double* hv_out, const double* box, std::string& err)
{
    if (dead_) return -1;
    if (hvp_ == nullptr) {
        err = library_ + ": rgpot_engine_hvp is not exported";
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    if (caps_ == nullptr) {
        err = library_ + ": rgpot_engine_hvp requires rgpot_engine_caps";
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    if (n_atoms <= 0 || positions == nullptr || direction == nullptr ||
        hv_out == nullptr) {
        err = library_ + ": rgpot_engine_hvp arguments are invalid";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    std::size_t n_coord = 0;
    std::size_t coord_bytes = 0;
    if (!coordBytes(n_atoms, n_coord, coord_bytes)) {
        err = library_ + ": rgpot_engine_hvp dimensions overflow";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    const std::size_t bad_position = firstNonFinite(positions, n_coord);
    if (bad_position != static_cast<std::size_t>(-1)) {
        err = library_ + ": the engine position at element " +
              std::to_string(bad_position) + " is not finite";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    const std::size_t bad_direction = firstNonFinite(direction, n_coord);
    if (bad_direction != static_cast<std::size_t>(-1)) {
        err = library_ + ": the engine direction at element " +
              std::to_string(bad_direction) + " is not finite";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    if (box != nullptr) {
        const std::size_t bad_box = firstNonFinite(box, 9);
        if (bad_box != static_cast<std::size_t>(-1)) {
            err = library_ + ": the engine box at element " +
                  std::to_string(bad_box) + " is not finite";
            return RGPOT_ENGINE_ERR_INVALID;
        }
    }
    if (rangesOverlap(direction, hv_out, coord_bytes)) {
        err = library_ + ": rgpot_engine_hvp direction and output overlap";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    EngineCaps capabilities;
    const int caps_status = caps(capabilities, err);
    if (caps_status != 0) return caps_status;
    if (capabilities.analytic_hvp == 0) {
        err = library_ + ": analytic_hvp is not advertised";
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    ScopedOracleThreads oracle_threads(oracle_threads_);
    const int status = callPluginInt(
        [&] {
            return reinterpret_cast<hvp_fn>(hvp_)(
                static_cast<RgpotEnginePot*>(pot_), n_atoms, positions,
                atomic_nrs, direction, hv_out, box);
        },
        dead_);
    return noteCall(status, "rgpot_engine_hvp", err);
}

int EnginePotential::taylorJet(long n_systems, long n_atoms,
                               const double* positions, const int* atomic_nrs,
                               const double* directions, long order,
                               double* jet_out, EngineDerivativeReport* report,
                               const double* boxes, std::string& err)
{
    if (dead_) return -1;
    if (taylor_jet_ == nullptr) {
        err = library_ + ": rgpot_engine_taylor_jet is not exported";
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    if (caps_ == nullptr) {
        err = library_ + ": rgpot_engine_taylor_jet requires rgpot_engine_caps";
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    if (order < 1) {
        err = library_ + ": a jet needs order at least 1";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    if (n_systems <= 0 || n_atoms <= 0 || positions == nullptr ||
        directions == nullptr || jet_out == nullptr) {
        err = library_ + ": rgpot_engine_taylor_jet arguments are invalid";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    EngineCaps capabilities;
    const int caps_status = caps(capabilities, err);
    if (caps_status != 0) return caps_status;
    if (capabilities.jet_order < 0) {
        err = library_ + ": the engine reports a negative jet order " +
              std::to_string(capabilities.jet_order);
        return RGPOT_ENGINE_ERR_INVALID;
    }
    if (order > capabilities.jet_order) {
        err = library_ + ": jet order " + std::to_string(order) +
              " requested; the engine serves " +
              std::to_string(capabilities.jet_order);
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    std::size_t n_coord = 0;
    if (!batchCoordCount(n_systems, n_atoms, n_coord)) {
        err = library_ + ": rgpot_engine_taylor_jet dimensions overflow";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    const std::size_t bad_position = firstNonFinite(positions, n_coord);
    if (bad_position != static_cast<std::size_t>(-1)) {
        err = library_ + ": the engine position at element " +
              std::to_string(bad_position) + " is not finite";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    const std::size_t bad_direction = firstNonFinite(directions, n_coord);
    if (bad_direction != static_cast<std::size_t>(-1)) {
        err = library_ + ": the engine direction at element " +
              std::to_string(bad_direction) + " is not finite";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    std::size_t box_elems = 0;
    if (boxes != nullptr) {
        if (!mulSizes(static_cast<std::size_t>(n_systems),
                      static_cast<std::size_t>(9), box_elems)) {
            err = library_ + ": rgpot_engine_taylor_jet dimensions overflow";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        const std::size_t bad_box = firstNonFinite(boxes, box_elems);
        if (bad_box != static_cast<std::size_t>(-1)) {
            err = library_ + ": the engine box at element " +
                  std::to_string(bad_box) + " is not finite";
            return RGPOT_ENGINE_ERR_INVALID;
        }
    }
    // jet_out is order blocks of n_coord. A later block still aliases.
    std::size_t coord_bytes = 0;
    std::size_t jet_bytes = 0;
    std::size_t number_bytes = 0;
    std::size_t box_bytes = 0;
    const std::size_t order_n = static_cast<std::size_t>(order);
    if (!mulSizes(n_coord, sizeof(double), coord_bytes) ||
        !mulSizes(order_n, coord_bytes, jet_bytes) ||
        (atomic_nrs != nullptr && !mulSizes(static_cast<std::size_t>(n_atoms),
                                            sizeof(int), number_bytes)) ||
        (boxes != nullptr && !mulSizes(box_elems, sizeof(double), box_bytes))) {
        err = library_ + ": rgpot_engine_taylor_jet dimensions overflow";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    if (rangesOverlap(positions, coord_bytes, jet_out, jet_bytes) ||
        rangesOverlap(directions, coord_bytes, jet_out, jet_bytes) ||
        rangesOverlap(atomic_nrs, number_bytes, jet_out, jet_bytes) ||
        rangesOverlap(boxes, box_bytes, jet_out, jet_bytes) ||
        rangesOverlap(directions, coord_bytes, positions, coord_bytes) ||
        rangesOverlap(directions, coord_bytes, atomic_nrs, number_bytes) ||
        rangesOverlap(directions, coord_bytes, boxes, box_bytes)) {
        err = library_ + ": rgpot_engine_taylor_jet inputs and output overlap";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    ScopedOracleThreads oracle_threads(oracle_threads_);
    RgpotEngineDerivativeReport raw{};
    const int status = callPluginInt(
        [&] {
            return reinterpret_cast<taylor_fn>(taylor_jet_)(
                static_cast<RgpotEnginePot*>(pot_), n_systems, n_atoms,
                positions, atomic_nrs, directions, order, jet_out,
                report != nullptr ? &raw : nullptr, boxes);
        },
        dead_);
    if (status != 0) return noteCall(status, "rgpot_engine_taylor_jet", err);
    std::size_t jet_len = 0;
    if (!mulSizes(order_n, n_coord, jet_len)) {
        err = library_ + ": rgpot_engine_taylor_jet dimensions overflow";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    const std::size_t bad_jet = firstNonFinite(jet_out, jet_len);
    if (bad_jet != static_cast<std::size_t>(-1)) {
        err = library_ + ": the engine jet at element " +
              std::to_string(bad_jet) + " is not finite";
        return RGPOT_ENGINE_ERR_INVALID;
    }
    if (report != nullptr && raw.tracked != 0) {
        if (raw.operations < 0) {
            err = library_ +
                  ": the engine reports a negative operation count " +
                  std::to_string(raw.operations);
            return RGPOT_ENGINE_ERR_INVALID;
        }
        if (!std::isfinite(raw.scale)) {
            err = library_ + ": the engine jet scale is not finite";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        if (raw.scale < 0.0) {
            err = library_ + ": the engine jet scale is negative";
            return RGPOT_ENGINE_ERR_INVALID;
        }
        report->tracked = raw.tracked;
        report->operations = raw.operations;
        report->scale = raw.scale;
    } else if (report != nullptr) {
        report->tracked = 0;
        report->operations = 0;
        report->scale = 0;
    }
    return RGPOT_ENGINE_OK;
}

int EnginePotential::setCache(const char* path, std::string& err)
{
    if (dead_) return -1;
    if (set_cache_ == nullptr) {
        err = library_ + ": rgpot_engine_set_cache is not exported";
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    ScopedOracleThreads oracle_threads(oracle_threads_);
    const int status = callPluginInt(
        [&] {
            return reinterpret_cast<set_cache_fn>(set_cache_)(
                static_cast<RgpotEnginePot*>(pot_), path);
        },
        dead_);
    return noteCall(status, "rgpot_engine_set_cache", err);
}

int EnginePotential::cacheCounts(std::uint64_t& computed, std::uint64_t& served,
                                 std::string& err)
{
    if (dead_) return -1;
    if (cache_counts_ == nullptr) {
        err = library_ + ": rgpot_engine_cache_counts is not exported";
        return RGPOT_ENGINE_ERR_UNSUPPORTED;
    }
    ScopedOracleThreads oracle_threads(oracle_threads_);
    const int status = callPluginInt(
        [&] {
            return reinterpret_cast<cache_counts_fn>(cache_counts_)(
                static_cast<RgpotEnginePot*>(pot_), &computed, &served);
        },
        dead_);
    return noteCall(status, "rgpot_engine_cache_counts", err);
}

std::string EnginePotential::lastError() const
{
    if (last_error_ == nullptr || pot_ == nullptr) return {};
    char buf[1024]{};
    std::size_t length = 0;
    try {
        length = reinterpret_cast<last_error_fn>(last_error_)(
            static_cast<const RgpotEnginePot*>(pot_), buf, sizeof buf);
    } catch (...) {
        dead_ = true;
        throw;
    }
    buf[sizeof buf - 1] = '\0';
    if (length == 0 || buf[0] == '\0') return {};
    return std::string(buf);
}

bool EnginePotential::unloadSafe() const
{
    // Minor 7 is the first stamp that defines rgpot_engine_unload_policy.
    constexpr unsigned short kUnloadPolicyMinor = 7;
    if (stamp_.minor < kUnloadPolicyMinor || unload_policy_ == nullptr) {
        return false;
    }
    return reinterpret_cast<unload_fn>(unload_policy_)() ==
           RGPOT_ENGINE_UNLOAD_SAFE;
}

PotentialWrapper EnginePotential::wrap(std::shared_ptr<EnginePotential> engine)
{
    if (!engine) {
        throw std::invalid_argument(
            "EnginePotential::wrap: engine must not be null");
    }
    auto wrapper = PotentialWrapper::from_force_with_uncertainty(
        [engine](long n, const double* positions, const int* atomic_nrs,
                 double* forces, double* energy, double* energy_noise_rms,
                 double* force_noise_rms, const double* box) {
            if (n <= 0) {
                throw std::invalid_argument(
                    "EnginePotential::wrap: n_atoms must be positive");
            }
            // The engine writes forces and energy as it evaluates. Hold
            // those in scratch until the variance validates. A null force
            // pointer is not a caller buffer; never pass one through.
            std::size_t n_coord = 0;
            if (forces != nullptr) {
                std::size_t bytes = 0;
                if (!coordBytes(n, n_coord, bytes)) {
                    throw std::invalid_argument(
                        "EnginePotential::wrap: n_atoms overflows");
                }
            }
            std::vector<double> scratch_forces(n_coord);
            double scratch_energy = 0.0;
            double variance = 0.0;
            const int status = engine->force(
                n, positions, atomic_nrs, box,
                n_coord > 0 ? scratch_forces.data() : nullptr,
                energy != nullptr ? &scratch_energy : nullptr, &variance);
            if (status != 0) {
                throw EngineError(engine->library(), status,
                                  describeStatus(engine->library(), status));
            }
            // The engine reports one variance scalar. An exact oracle writes
            // 0. A surrogate writes its posterior energy variance, and that
            // is the host's force-noise channel. Publish the caller buffers
            // only after that variance validates.
            const double force_noise =
                validatedForceVariance(engine->library(), variance);
            if (n_coord > 0)
                std::copy_n(scratch_forces.data(), n_coord, forces);
            if (energy != nullptr) *energy = scratch_energy;
            if (energy_noise_rms) *energy_noise_rms = 0.0;
            if (force_noise_rms) *force_noise_rms = force_noise;
        });
    if (engine->hasBatch()) {
        wrapper.setForceBatch([engine](long n, std::size_t systems,
                                       const double* positions,
                                       const int* atomic_nrs, double* forces,
                                       double* energies,
                                       double* force_noise_rms,
                                       const double* box) {
            if (n <= 0) {
                throw std::invalid_argument(
                    "EnginePotential::wrap: n_atoms must be positive");
            }
            // The host's batch surface shares one box; the engine takes one
            // per system. A null box is no cell: the single call forwards
            // it, and the engine ABI copies a box only when it is present.
            if (systems >
                static_cast<std::size_t>(std::numeric_limits<long>::max())) {
                throw std::invalid_argument(
                    "EnginePotential::wrap: batch system count overflows");
            }
            const long n_systems = static_cast<long>(systems);
            std::size_t dof = 0;
            std::size_t dof_bytes = 0;
            if (!coordBytes(n, dof, dof_bytes)) {
                throw std::invalid_argument(
                    "EnginePotential::wrap: n_atoms overflows");
            }
            std::size_t box_elems = 0;
            if (box != nullptr &&
                !mulSizes(systems, static_cast<std::size_t>(9), box_elems)) {
                throw std::invalid_argument(
                    "EnginePotential::wrap: batch dimensions overflow");
            }
            std::vector<double> boxes;
            const double* engine_boxes = nullptr;
            if (box != nullptr) {
                boxes.resize(box_elems);
                for (std::size_t s = 0; s < systems; ++s)
                    std::copy(box, box + 9, boxes.begin() + 9 * s);
                engine_boxes = boxes.data();
            }
            // Publish nothing until every system validates. The engine
            // writes forces and energies as it goes, and a later invalid
            // variance must leave the caller buffers as they were. A null
            // caller pointer is not a caller buffer: scratch exists only
            // for a pointer the caller passed, and nullptr is forwarded,
            // as the single call does.
            std::size_t force_elems = 0;
            if (forces != nullptr && !mulSizes(systems, dof, force_elems)) {
                throw std::invalid_argument(
                    "EnginePotential::wrap: batch dimensions overflow");
            }
            std::vector<double> scratch_forces;
            std::vector<double> scratch_energies;
            if (forces != nullptr) scratch_forces.resize(force_elems);
            if (energies != nullptr) scratch_energies.resize(systems);
            std::vector<double> variances(systems);
            const int status = engine->forceBatch(
                n_systems, n, positions, atomic_nrs, engine_boxes,
                forces != nullptr ? scratch_forces.data() : nullptr,
                energies != nullptr ? scratch_energies.data() : nullptr,
                variances.data());
            if (status != 0) {
                throw EngineError(engine->library(), status,
                                  describeStatus(engine->library(), status));
            }
            std::vector<double> scratch_noise(systems);
            for (std::size_t s = 0; s < systems; ++s) {
                scratch_noise[s] =
                    validatedForceVariance(engine->library(), variances[s]);
            }
            if (forces != nullptr) {
                std::copy_n(scratch_forces.data(), scratch_forces.size(),
                            forces);
            }
            if (energies != nullptr) {
                std::copy_n(scratch_energies.data(), systems, energies);
            }
            if (force_noise_rms != nullptr) {
                std::copy_n(scratch_noise.data(), systems, force_noise_rms);
            }
        });
    }
    if (engine->hvp_ != nullptr && engine->caps_ != nullptr) {
        EngineCaps capabilities;
        std::string caps_err;
        if (engine->caps(capabilities, caps_err) == RGPOT_ENGINE_OK &&
            capabilities.analytic_hvp != 0) {
            wrapper.setHvp([engine](long n, const double* positions,
                                    const int* atomic_nrs,
                                    const double* direction, double* hv_out,
                                    const double* box) {
                if (n <= 0 || positions == nullptr || direction == nullptr ||
                    hv_out == nullptr) {
                    throw std::invalid_argument(
                        "EnginePotential::wrap: invalid HVP arguments");
                }
                std::size_t n_coord = 0;
                std::size_t bytes = 0;
                if (!coordBytes(n, n_coord, bytes)) {
                    throw std::invalid_argument(
                        "EnginePotential::wrap: n_atoms overflows");
                }
                std::vector<double> scratch_hv(n_coord);
                std::string err;
                const int status =
                    engine->hvp(n, positions, atomic_nrs, direction,
                                scratch_hv.data(), box, err);
                if (status != RGPOT_ENGINE_OK) {
                    throw EngineError(
                        engine->library(), status,
                        err.empty() ? describeStatus(engine->library(), status)
                                    : err);
                }
                const std::size_t bad =
                    firstNonFinite(scratch_hv.data(), n_coord);
                if (bad != static_cast<std::size_t>(-1)) {
                    throw std::domain_error(
                        engine->library() +
                        ": engine HVP output at element " +
                        std::to_string(bad) + " is not finite");
                }
                std::copy_n(scratch_hv.data(), n_coord, hv_out);
            });
        }
    }
    return wrapper;
}

}  // namespace pot
