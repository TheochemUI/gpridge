// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_POTENTIALS_ENGINEPOTENTIAL_H_
#define GPR_POTENTIALS_ENGINEPOTENTIAL_H_

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "PotentialWrapper.h"

namespace pot {

/// A failed engine evaluation. The engine ABI returns a three-valued status:
/// positive means the evaluation failed at this input and the caller may
/// evaluate elsewhere, negative means the instance is unusable.
class EngineError : public std::runtime_error {
public:
    EngineError(std::string library, int status, const std::string& what);

    [[nodiscard]] int status() const noexcept
    {
        return status_;
    }
    [[nodiscard]] bool fatal() const noexcept
    {
        return status_ < 0;
    }
    [[nodiscard]] const std::string& library() const noexcept
    {
        return library_;
    }

private:
    std::string library_;
    int status_;
};

/// A potential reached through an rgpot engine plugin: a shared library that
/// exports the versioned `rgpot_engine_*` C function table. The host never
/// links the backend; which library is dlopened selects it, and its
/// configuration travels as the engine's own capnp params message.
///
/// One instance owns one engine handle. The ABI makes no thread-safety
/// statement, so a handle serves one thread; a host that calls the oracle
/// from several threads opens one instance per thread.
class EnginePotential {
public:
    /// @param library  path or soname handed to dlopen (RTLD_LOCAL).
    /// @param config   capnp flat-array message for the engine's params arm.
    /// @param err      failure detail when construction returns nullptr.
    /// @param torch_cuda  the engine evaluates on a CUDA device: load the
    ///     libtorch_cuda runtime next to the libtorch_cpu the engine brought
    ///     in before the engine is created. A torch engine links libtorch_cpu
    ///     only, and the CUDA hooks register when libtorch_cuda is loaded.
    static std::unique_ptr<EnginePotential> open(
        const std::string& library, const std::vector<unsigned char>& config,
        std::string& err, bool torch_cuda = false);

    ~EnginePotential();
    EnginePotential(const EnginePotential&) = delete;
    EnginePotential& operator=(const EnginePotential&) = delete;

    /// Energy and forces for one system. Returns the engine status; zero is
    /// success. @p variance may be null.
    int force(long n_atoms, const double* positions, const int* atomic_nrs,
              const double* box, double* forces, double* energy,
              double* variance);

    [[nodiscard]] bool hasHessianVector() const noexcept
    {
        return hvp_ != nullptr;
    }

    /// Analytic energy-Hessian action. Returns the engine status.
    int hessianVector(long n_atoms, const double* positions,
                      const int* atomic_nrs, const double* direction,
                      const double* box, double* action);

    /// True when the engine exports `rgpot_engine_force_batch`.
    [[nodiscard]] bool hasBatch() const noexcept
    {
        return batch_ != nullptr;
    }

    /// Strided-uniform batch: @p n_systems systems of one composition.
    /// @p boxes holds 9 doubles per system.
    int forceBatch(long n_systems, long n_atoms, const double* positions,
                   const int* atomic_nrs, const double* boxes, double* forces,
                   double* energies, double* variances);

    /// Monotone model-state counter; zero for an engine without one.
    [[nodiscard]] unsigned long long modelState() const;

    /// Send a runtime hint message; returns the engine status, or -1 when
    /// the engine exports no hint entry point.
    int hint(const std::vector<unsigned char>& message, std::string& err);

    [[nodiscard]] int abiVersion() const noexcept
    {
        return abi_version_;
    }
    [[nodiscard]] const std::string& library() const noexcept
    {
        return library_;
    }
    /// Absolute path of the loaded object, from the dynamic loader.
    [[nodiscard]] const std::string& resolvedPath() const noexcept
    {
        return resolved_path_;
    }
    /// True once a negative status was returned: the handle is unusable.
    [[nodiscard]] bool dead() const noexcept
    {
        return dead_;
    }

    /// Adapt a shared engine handle to the host's potential interface.
    /// Positive statuses throw EngineError; negative statuses mark the
    /// handle dead and throw as well.
    static PotentialWrapper wrap(std::shared_ptr<EnginePotential> engine);

private:
    EnginePotential() = default;

    void* handle_ = nullptr;
    void* pot_ = nullptr;
    void* force_ = nullptr;
    void* hvp_ = nullptr;
    void* batch_ = nullptr;
    /// The CUDA torch runtime loaded for this engine; it stays loaded.
    void* torch_cuda_ = nullptr;
    void* destroy_ = nullptr;
    void* model_state_ = nullptr;
    void* hint_ = nullptr;
    int abi_version_ = 0;
    bool dead_ = false;
    std::string library_;
    std::string resolved_path_;
};

}  // namespace pot

#endif
