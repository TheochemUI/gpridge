// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_POTENTIALS_ENGINEPOTENTIAL_H_
#define GPR_POTENTIALS_ENGINEPOTENTIAL_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "PotentialWrapper.h"
#include "gpr_engine_curvature.h"
#include "rgpot_engine_c_abi.h"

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
/// Compatibility identity of a loaded plugin. A library that does not export
/// `rgpot_engine_abi_stamp` is minor 0, layout revision 1.
struct EngineAbiStamp {
    unsigned short major = 1;
    unsigned short minor = 0;
    unsigned short layout = 1;
};

/// Capabilities the plugin wrote into `RgpotEngineCaps`. A field the plugin's
/// size prefix does not cover stays zero, so `jet_order` of a struct that
/// ends at `analytic_hvp` is zero.
struct EngineCaps {
    int reentrancy = 0;
    int per_image_instances = 0;
    int batched = 0;
    int periodic = 0;
    int stress = 0;
    int group_collective = 0;
    int orbital_selection = 0;
    int orbital_copy = 0;
    int analytic_hvp = 0;
    int jet_order = 0;
};

/// Roundoff report of `rgpot_engine_taylor_jet`. `tracked` is zero when the
/// engine does not count its arithmetic, and then the other fields are zero.
struct EngineDerivativeReport {
    int tracked = 0;
    long long operations = 0;
    double scale = 0;
};

/// One instance owns one engine handle. `caps().reentrancy` says whether the
/// plugin allows concurrent calls on that handle. This host still uses one
/// handle from one thread; a caller that evaluates from several threads opens
/// one instance per thread.
class EnginePotential {
public:
    /// @param library  path or soname handed to dlopen (RTLD_LOCAL).
    /// @param config   capnp flat-array message for the engine's params arm.
    /// @param err      failure detail when construction returns nullptr.
    /// @param torch_cuda  the engine evaluates on a CUDA device: load the
    ///     libtorch_cuda runtime next to the libtorch_cpu the engine brought
    ///     in before the engine is created. A torch engine links libtorch_cpu
    ///     only, and the CUDA hooks register when libtorch_cuda is loaded.
    /// @param oracle_threads Evaluation thread count; at least one.
    static std::unique_ptr<EnginePotential> open(
        const std::string& library, const std::vector<unsigned char>& config,
        std::string& err, bool torch_cuda = false, int oracle_threads = 1);

    ~EnginePotential();
    EnginePotential(const EnginePotential&) = delete;
    EnginePotential& operator=(const EnginePotential&) = delete;

    /// Energy and forces for one system. Returns the engine status; zero is
    /// success. @p variance may be null. A negative atom count, or a
    /// coordinate count that does not fit in size_t, is
    /// RGPOT_ENGINE_ERR_INVALID and does not call the plugin.
    int force(long n_atoms, const double* positions, const int* atomic_nrs,
              const double* box, double* forces, double* energy,
              double* variance);

    /// True when the engine exports `rgpot_engine_force_batch`.
    [[nodiscard]] bool hasBatch() const noexcept
    {
        return batch_ != nullptr;
    }

    /// Strided-uniform batch: @p n_systems systems of one composition.
    /// @p boxes holds 9 doubles per system. A negative count, or a product
    /// that does not fit in size_t, is RGPOT_ENGINE_ERR_INVALID and does not
    /// call the plugin.
    int forceBatch(long n_systems, long n_atoms, const double* positions,
                   const int* atomic_nrs, const double* boxes, double* forces,
                   double* energies, double* variances);

    /// True when the engine exports `rgpot_engine_set_callbacks`.
    [[nodiscard]] bool hasCallbacks() const noexcept
    {
        return set_callbacks_ != nullptr;
    }

    /// Register host callbacks for a learning engine.
    int setCallbacks(const RgpotEngineCallbacks& callbacks);

    /// True when the engine exports `rgpot_engine_hessian_checked`.
    [[nodiscard]] bool hasHessianChecked() const noexcept
    {
        return hessian_checked_ != nullptr;
    }

    /// Extent-checked dense Hessian at one geometry.
    int hessianChecked(long n_atoms, const double* positions,
                       std::size_t positions_len, const int* atomic_nrs,
                       double* hessian_out, std::size_t hessian_len,
                       const double* box);

    /// True when the engine exports `rgpot_engine_hessian_action_checked`.
    [[nodiscard]] bool hasHessianActionChecked() const noexcept
    {
        return hessian_action_checked_ != nullptr;
    }

    /// Extent-checked Hessian-vector product with optional operation
    /// accounting.
    int hessianActionChecked(long n_atoms, const double* positions,
                             std::size_t positions_len, const int* atomic_nrs,
                             const double* direction, std::size_t direction_len,
                             double* hv_out, std::size_t hv_len,
                             const double* box, unsigned long long* ops_out,
                             double* scale_out);

    /// True when the engine exports
    /// `rgpot_engine_prediction_supported_checked`.
    [[nodiscard]] bool hasPredictionSupportedChecked() const noexcept
    {
        return prediction_supported_checked_ != nullptr;
    }

    /// Extent-checked prediction-support query.
    int predictionSupportedChecked(long n_atoms, const double* positions,
                                   std::size_t positions_len,
                                   const int* atomic_nrs, const double* box,
                                   int* supported_out);

    /// True when the engine exports `rgpot_engine_gpr_stats`.
    [[nodiscard]] bool hasGprStats() const noexcept
    {
        return gpr_stats_ != nullptr;
    }

    /// Read learning-engine operation counters.
    int gprStats(RgpotEngineGprStats& stats_out) const;

    /// Monotone model-state counter; zero for an engine without one.
    [[nodiscard]] unsigned long long modelState() const;

    /// Send a runtime hint message; returns the engine status, or -1 when
    /// the engine exports no hint entry point.
    int hint(const std::vector<unsigned char>& message, std::string& err);

    /// The stamp the plugin reported, or {1, 0, 1} when it exports none.
    [[nodiscard]] EngineAbiStamp abiStamp() const noexcept
    {
        return stamp_;
    }

    /// `rgpot_engine_caps`. Returns 3 when the plugin exports no caps symbol.
    /// `jet_order` is zero when the written size ends before that field.
    int caps(EngineCaps& out, std::string& err);

    /// Analytic Hessian-vector product. Returns 3 when the plugin does not
    /// export `rgpot_engine_hvp` or `rgpot_engine_caps`, or when `analytic_hvp`
    /// is clear. A negative status marks the handle dead.
    int hvp(long n_atoms, const double* positions, const int* atomic_nrs,
            const double* direction, double* hv_out, const double* box,
            std::string& err);

    /// Directional derivatives of the gradient up to `order`, one uniform
    /// batch. Returns 3 when the plugin exports no jet or caps symbol, or
    /// when `order` exceeds `jet_order`. A non-finite position, direction or
    /// cell, an order below 1, and a negative or non-finite report scale are
    /// status 1 and do not replace `report`. Inputs and output must not
    /// overlap.
    int taylorJet(long n_systems, long n_atoms, const double* positions,
                  const int* atomic_nrs, const double* directions, long order,
                  double* jet_out, EngineDerivativeReport* report,
                  const double* boxes, std::string& err);

    /// Attach a persistent result cache, or detach it when `path` is null.
    /// Returns 3 when the plugin exports no `rgpot_engine_set_cache`.
    int setCache(const char* path, std::string& err);

    /// Kernel-computed and cache-served counts since the cache was attached.
    /// Returns 3 when the plugin exports no query, or when none is attached.
    int cacheCounts(std::uint64_t& computed, std::uint64_t& served,
                    std::string& err);

    /// Text of `rgpot_engine_last_error`, or empty when the plugin exports
    /// none or there is no message.
    [[nodiscard]] std::string lastError() const;

    /// True only when the stamp minor is at least 7 and
    /// `rgpot_engine_unload_policy` returns `RGPOT_ENGINE_UNLOAD_SAFE`.
    [[nodiscard]] bool unloadSafe() const;

    [[nodiscard]] int abiVersion() const noexcept
    {
        return abi_version_;
    }
    /// OpenMP team requested explicitly by the host for every engine call.
    [[nodiscard]] int threadCount() const noexcept
    {
        return oracle_threads_;
    }
    void setThreadCount(int threads);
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

    /// Records a negative status as fatal and copies `rgpot_engine_last_error`
    /// into `err` when the status is nonzero.
    int noteCall(int status, const char* operation, std::string& err);

    void* handle_ = nullptr;
    void* pot_ = nullptr;
    void* force_ = nullptr;
    void* batch_ = nullptr;
    void* set_callbacks_ = nullptr;
    void* hessian_checked_ = nullptr;
    void* hessian_action_checked_ = nullptr;
    void* prediction_supported_checked_ = nullptr;
    void* gpr_stats_ = nullptr;
    /// libtorch_cuda.so is pinned with RTLD_NODELETE in open(). This is
    /// not an owning dl handle.
    void* torch_cuda_ = nullptr;
    void* destroy_ = nullptr;
    void* model_state_ = nullptr;
    void* hint_ = nullptr;
    void* set_num_threads_ = nullptr;
    void* caps_ = nullptr;
    void* hvp_ = nullptr;
    void* taylor_jet_ = nullptr;
    void* set_cache_ = nullptr;
    void* cache_counts_ = nullptr;
    void* unload_policy_ = nullptr;
    void* last_error_ = nullptr;
    EngineAbiStamp stamp_{};
    int abi_version_ = 0;
    int oracle_threads_ = 1;
    mutable bool dead_ = false;
    std::string library_;
    std::string resolved_path_;
};

}  // namespace pot

#endif
