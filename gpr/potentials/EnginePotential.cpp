// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "EnginePotential.h"

#include <dlfcn.h>
#include <unistd.h>
#include <link.h>

#include <algorithm>
#include <cstdlib>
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
    ScopedOracleThreads() : saved_omp(omp_get_max_threads())
    {
        int target = 1;
        if (const char* env = std::getenv("RGPOT_OMP_NUM_THREADS");
            env != nullptr && env[0] != '\0') {
            const int parsed = std::atoi(env);
            if (parsed > 0) target = parsed;
        }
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
#endif
};

using create_fn = RgpotEnginePot* (*)(const void*, std::size_t, char*,
                                      std::size_t);
using destroy_fn = void (*)(RgpotEnginePot*);
using force_fn = int (*)(RgpotEnginePot*, long, const double*, const int*,
                         double*, double*, double*, const double*,
                         rgpot_engine_coord_transform, void*);
using hvp_fn = int (*)(RgpotEnginePot*, long, const double*, const int*,
                       const double*, double*, const double*);
using batch_fn = int (*)(RgpotEnginePot*, long, long, const double*, const int*,
                         double*, double*, double*, const double*,
                         rgpot_engine_coord_transform, void*);
using caps_fn = int (*)(const RgpotEnginePot*, RgpotEngineCaps*);
using state_fn = unsigned long long (*)(const RgpotEnginePot*);
using hint_fn = int (*)(RgpotEnginePot*, const void*, std::size_t, char*,
                        std::size_t);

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
    return library + ": engine evaluation " +
           (status < 0 ? "failed fatally" : "failed at this input") +
           " (status " + std::to_string(status) + ")";
}

}  // namespace

EngineError::EngineError(std::string library, int status,
                         const std::string& what)
    : std::runtime_error(what), library_(std::move(library)), status_(status)
{
}

std::unique_ptr<EnginePotential> EnginePotential::open(
    const std::string& library, const std::vector<unsigned char>& config,
    std::string& err, bool torch_cuda)
{
    if (library.empty()) {
        err = "no engine library for this oracle";
        return nullptr;
    }
    // RTLD_LOCAL, unlike the host's RTLD_GLOBAL: two engines may link
    // different builds of the same backend, and promoting one's symbols to
    // global would let it answer the other's calls.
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
    const int version = abi();
    if (version != RGPOT_ENGINE_ABI_VERSION) {
        dlclose(handle);
        err = library + ": engine C ABI version " + std::to_string(version) +
              " does not match the host's " +
              std::to_string(RGPOT_ENGINE_ABI_VERSION);
        return nullptr;
    }

    // An AOTI package's compiled model needs libtorch.so. An engine may link
    // only libtorch_cpu and libc10, and a model whose own run path names the
    // environment it was exported in does not search the driver's run paths,
    // so libtorch.so is loaded here from beside the engine's libtorch_cpu; the
    // model's dependency then resolves to it by name. It stays loaded, as the
    // CUDA runtime does, since torch keeps process-wide state.
    const std::string torch_dir = torchLibraryDirectory(handle);
    if (!torch_dir.empty()) {
        const std::string torch_library = torch_dir + "libtorch.so";
        if (::access(torch_library.c_str(), F_OK) == 0 &&
            dlopen(torch_library.c_str(), RTLD_NOW | RTLD_LOCAL) == nullptr) {
            const char* e = dlerror();
            const std::string loader_error = e != nullptr ? e : "unknown";
            dlclose(handle);
            err = "dlopen " + torch_library + ": " + loader_error;
            return nullptr;
        }
    }

    void* cuda_runtime = nullptr;
    if (torch_cuda) {
        // libtorch_cuda registers the CUDA device hooks with the
        // libtorch_cpu already loaded for the engine; the loader resolves
        // its libtorch_cpu dependency to that same instance.
        if (torch_dir.empty()) {
            dlclose(handle);
            err = library +
                  ": a CUDA device was requested but the engine loads no "
                  "libtorch_cpu";
            return nullptr;
        }
        const std::string cuda_library = torch_dir + "libtorch_cuda.so";
        cuda_runtime = dlopen(cuda_library.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (cuda_runtime == nullptr) {
            const char* e = dlerror();
            const std::string loader_error = e != nullptr ? e : "unknown";
            dlclose(handle);
            err = "dlopen " + cuda_library + ": " + loader_error +
                  " (a CUDA device needs the CUDA build of torch next to "
                  "the engine's libtorch_cpu)";
            return nullptr;
        }
    }

    char errbuf[1024]{};
    RgpotEnginePot* pot = create(config.empty() ? nullptr : config.data(),
                                 config.size(), errbuf, sizeof errbuf);
    if (pot == nullptr) {
        dlclose(handle);
        err = library + ": create failed: " + errbuf;
        return nullptr;
    }

    std::unique_ptr<EnginePotential> self(new EnginePotential());
    self->handle_ = handle;
    self->pot_ = pot;
    self->force_ = reinterpret_cast<void*>(force);
    void* hvp = dlsym(handle, "rgpot_engine_hvp");
    const auto caps =
        reinterpret_cast<caps_fn>(dlsym(handle, "rgpot_engine_caps"));
    RgpotEngineCaps engine_caps{};
    engine_caps.size = sizeof engine_caps;
    if (hvp != nullptr && caps != nullptr && caps(pot, &engine_caps) == 0 &&
        engine_caps.analytic_hvp != 0)
        self->hvp_ = hvp;
    self->batch_ = dlsym(handle, "rgpot_engine_force_batch");
    self->torch_cuda_ = cuda_runtime;
    self->destroy_ = reinterpret_cast<void*>(destroy);
    self->model_state_ = dlsym(handle, "rgpot_engine_model_state");
    self->hint_ = dlsym(handle, "rgpot_engine_hint");
    self->abi_version_ = version;
    self->library_ = library;
    self->resolved_path_ = library;
    struct link_map* map = nullptr;
    if (dlinfo(handle, RTLD_DI_LINKMAP, &map) == 0 && map != nullptr &&
        map->l_name != nullptr && map->l_name[0] != '\0') {
        self->resolved_path_ = map->l_name;
    }
    return self;
}

EnginePotential::~EnginePotential()
{
    if (pot_ != nullptr && destroy_ != nullptr) {
        reinterpret_cast<destroy_fn>(destroy_)(
            static_cast<RgpotEnginePot*>(pot_));
    }
    // The handle outlives the potential deliberately: the engine's own
    // teardown runs inside destroy, and unloading first would pull the code
    // out from under it.
    if (handle_ != nullptr) dlclose(handle_);
}

int EnginePotential::force(long n_atoms, const double* positions,
                           const int* atomic_nrs, const double* box,
                           double* forces, double* energy, double* variance)
{
    if (dead_) return -1;
    ScopedOracleThreads oracle_threads;
    const int status = reinterpret_cast<force_fn>(force_)(
        static_cast<RgpotEnginePot*>(pot_), n_atoms, positions, atomic_nrs,
        forces, energy, variance, box, nullptr, nullptr);
    if (status < 0) dead_ = true;
    return status;
}

int EnginePotential::hessianVector(long n_atoms, const double* positions,
                                   const int* atomic_nrs,
                                   const double* direction, const double* box,
                                   double* action)
{
    if (hvp_ == nullptr) return RGPOT_ENGINE_ERR_UNSUPPORTED;
    if (dead_) return -1;
    ScopedOracleThreads oracle_threads;
    const int status = reinterpret_cast<hvp_fn>(hvp_)(
        static_cast<RgpotEnginePot*>(pot_), n_atoms, positions, atomic_nrs,
        direction, action, box);
    if (status < 0) dead_ = true;
    return status;
}

int EnginePotential::forceBatch(long n_systems, long n_atoms,
                                const double* positions, const int* atomic_nrs,
                                const double* boxes, double* forces,
                                double* energies, double* variances)
{
    if (batch_ == nullptr) return -1;
    if (dead_) return -1;
    ScopedOracleThreads oracle_threads;
    const int status = reinterpret_cast<batch_fn>(batch_)(
        static_cast<RgpotEnginePot*>(pot_), n_systems, n_atoms, positions,
        atomic_nrs, forces, energies, variances, boxes, nullptr, nullptr);
    if (status < 0) dead_ = true;
    return status;
}

unsigned long long EnginePotential::modelState() const
{
    if (model_state_ == nullptr) return 0;
    return reinterpret_cast<state_fn>(model_state_)(
        static_cast<const RgpotEnginePot*>(pot_));
}

int EnginePotential::hint(const std::vector<unsigned char>& message,
                          std::string& err)
{
    if (hint_ == nullptr) {
        err = library_ + ": engine exports no hint entry point";
        return -1;
    }
    char errbuf[1024]{};
    const int status = reinterpret_cast<hint_fn>(hint_)(
        static_cast<RgpotEnginePot*>(pot_), message.data(), message.size(),
        errbuf, sizeof errbuf);
    if (status != 0) err = library_ + ": hint rejected: " + errbuf;
    return status;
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
            double variance = 0.0;
            const int status = engine->force(n, positions, atomic_nrs, box,
                                             forces, energy, &variance);
            if (status != 0) {
                throw EngineError(engine->library(), status,
                                  describeStatus(engine->library(), status));
            }
            // The engine reports one variance scalar; the host's channel for
            // an oracle's own uncertainty is the force noise.
            if (energy_noise_rms) *energy_noise_rms = 0.0;
            if (force_noise_rms) *force_noise_rms = variance;
        });
    if (engine->hasBatch()) {
        wrapper.setForceBatch([engine](long n, std::size_t systems,
                                       const double* positions,
                                       const int* atomic_nrs, double* forces,
                                       double* energies, double* variances,
                                       const double* box) {
            // The host's batch surface shares one box; the engine takes one
            // per system.
            std::vector<double> boxes(9 * systems);
            for (std::size_t s = 0; s < systems; ++s) {
                std::copy(box, box + 9, boxes.begin() + 9 * s);
            }
            // The engine's variance is the host's force noise channel, as
            // in the single call above.
            const int status = engine->forceBatch(
                static_cast<long>(systems), n, positions, atomic_nrs,
                boxes.data(), forces, energies, variances);
            if (status != 0) {
                throw EngineError(engine->library(), status,
                                  describeStatus(engine->library(), status));
            }
        });
    }
    if (engine->hasHessianVector()) {
        wrapper.setHessianVector([engine](long n, const double* positions,
                                          const int* atomic_nrs,
                                          const double* direction,
                                          double* action, const double* box) {
            const int status = engine->hessianVector(n, positions, atomic_nrs,
                                                     direction, box, action);
            if (status != 0) {
                throw EngineError(engine->library(), status,
                                  describeStatus(engine->library(), status));
            }
        });
    }
    return wrapper;
}

}  // namespace pot
