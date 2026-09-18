// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_OBJECTIVE_H_
#define GPR_ML_RGMIN_OBJECTIVE_H_

#ifdef USE_RGMIN

#include <rgmin.h>

#include <Eigen/Core>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "../../structures/Structures.h"
#include "MapObjective.h"

namespace funcmin {

/// Owns the tensor descriptor; the referenced coordinate storage is borrowed
/// and must outlive the handle. Destruction releases the descriptor only.
struct RgminTensorDeleter {
    void operator()(DLManagedTensorVersioned* tensor) const noexcept;
};
using RgminTensorHandle =
    std::unique_ptr<DLManagedTensorVersioned, RgminTensorDeleter>;

/// Captures the first callback exception without unwinding through the C ABI.
/// A failed context rejects every subsequent callback in the same fit.
class RgminCallbackFailure {
public:
    [[nodiscard]] bool failed() const noexcept
    {
        return bool(error_);
    }
    rgmin_status_t capture(const char* callback) noexcept;
    void report() const noexcept;

    template <std::invocable Callback>
        requires std::same_as<std::invoke_result_t<Callback>, rgmin_status_t>
    rgmin_status_t invoke(const char* name, Callback&& callback) noexcept
    {
        if (failed()) return RGMIN_INTERNAL_ERROR;
        try {
            return std::invoke(std::forward<Callback>(callback));
        } catch (...) {
            return capture(name);
        }
    }

private:
    std::exception_ptr error_;
    const char* callback_ = nullptr;
};

}  // namespace funcmin

namespace funcmin {

Eigen::Map<const Eigen::VectorXd> tensorToVec(
    const DLManagedTensorVersioned* tensor);
Eigen::Map<Eigen::VectorXd> tensorToVec(DLManagedTensorVersioned* tensor);

/// Synchronous objective view shared by the SCG and gradient-only adapters.
/// Input arrays, the model and the member function remain valid for the whole
/// minimize/step call. Model mutation belongs to the objective; coordinate
/// publication belongs to the optimizer adapter after callback success.
template <typename ClassName, typename FuncName>
struct RgminNlmlCtx {
    const gpr::EigenMatrix& x;
    const Eigen::VectorXd& x_ind;
    const Eigen::VectorXd& y;
    ClassName& holder;
    const FuncName func;
    const MapObjectiveConfig& map_cfg;
    const bool exact_curvature;
    Eigen::VectorXd cached_w;
    Eigen::VectorXd cached_g;
    double cached_energy = 0.0;
    bool cache_ok = false;
    bool trace_evaluations = false;
    RgminCallbackFailure failure;

    RgminNlmlCtx(const gpr::EigenMatrix& positions,
                 const Eigen::VectorXd& indices, const Eigen::VectorXd& targets,
                 ClassName& model, FuncName objective,
                 const MapObjectiveConfig& configuration,
                 bool use_exact_curvature)
        : x(positions),
          x_ind(indices),
          y(targets),
          holder(model),
          func(objective),
          map_cfg(configuration),
          exact_curvature(use_exact_curvature)
    {
        if (func == nullptr)
            throw std::invalid_argument("rgmin requires an objective function");
    }

    rgmin_status_t captureCallbackError(const char* callback) noexcept
    {
        cache_ok = false;
        return failure.capture(callback);
    }

    void evalAt(const Eigen::VectorXd& w)
    {
        if (cache_ok && cached_w.size() == w.size() &&
            (cached_w - w).lpNorm<Eigen::Infinity>() == 0.0) {
            return;
        }
        cache_ok = false;
        cached_w = w;
        cached_g.resize(w.size());
        if (!mapParametersInDomain(w, map_cfg)) {
            cached_energy = std::numeric_limits<double>::infinity();
            cached_g.setConstant(std::numeric_limits<double>::quiet_NaN());
            cache_ok = true;
            return;
        }
        cached_energy = 0.0;
        gpr::EnergyAndGradient eg(cached_energy, cached_g);
        (holder.*func)(w, x, x_ind, y, eg);
        cache_ok = true;
        if (trace_evaluations) {
            double value = cached_energy;
            Eigen::VectorXd gradient = cached_g;
            applyMapPenalty(w, map_cfg, value, &gradient);
            std::fprintf(stderr, "[map-evaluation] value=%.17g theta=", value);
            for (Eigen::Index i = 0; i < w.size(); ++i)
                std::fprintf(stderr, " %.17g", w(i));
            std::fprintf(stderr, " gradient=");
            for (Eigen::Index i = 0; i < gradient.size(); ++i)
                std::fprintf(stderr, " %.17g", gradient(i));
            std::fprintf(stderr, "\n");
        }
    }
};

template <typename Ctx>
rgmin_status_t rgminEval(void* user, const DLManagedTensorVersioned* x,
                         double* value_out) noexcept
{
    auto* ctx = static_cast<Ctx*>(user);
    *value_out = std::numeric_limits<double>::infinity();
    if (ctx->failure.failed()) return RGMIN_INTERNAL_ERROR;
    try {
        const Eigen::VectorXd w = tensorToVec(x);
        ctx->evalAt(w);
        double energy = ctx->cached_energy;
        if (ctx->cached_g.size() != w.size() || !std::isfinite(energy))
            return RGMIN_SUCCESS;
        applyMapPenalty(w, ctx->map_cfg, energy, nullptr);
        *value_out = energy;
        return RGMIN_SUCCESS;
    } catch (...) {
        return ctx->captureCallbackError("objective");
    }
}

template <typename Ctx>
rgmin_status_t rgminGrad(void* user, const DLManagedTensorVersioned* x,
                         DLManagedTensorVersioned* grad_out) noexcept
{
    auto* ctx = static_cast<Ctx*>(user);
    auto* gp = reinterpret_cast<double*>(
        static_cast<uint8_t*>(grad_out->dl_tensor.data) +
        static_cast<std::size_t>(grad_out->dl_tensor.byte_offset));
    Eigen::Map<Eigen::VectorXd> gout(gp, grad_out->dl_tensor.shape[0]);
    gout.setConstant(std::numeric_limits<double>::quiet_NaN());
    if (ctx->failure.failed()) return RGMIN_INTERNAL_ERROR;
    try {
        const Eigen::VectorXd w = tensorToVec(x);
        ctx->evalAt(w);
        double energy = ctx->cached_energy;
        Eigen::VectorXd g = ctx->cached_g;
        if (g.size() != w.size() || g.size() != gout.size() ||
            !std::isfinite(energy))
            return RGMIN_SUCCESS;
        applyMapPenalty(w, ctx->map_cfg, energy, &g);
        projectMapGradient(ctx->map_cfg, g);
        gout = g;
        return RGMIN_SUCCESS;
    } catch (...) {
        return ctx->captureCallbackError("gradient");
    }
}

template <typename Ctx>
rgmin_status_t rgminCurv(void* user, const DLManagedTensorVersioned* x,
                         const DLManagedTensorVersioned* d,
                         double* curv_out) noexcept
{
    auto* ctx = static_cast<Ctx*>(user);
    *curv_out = std::numeric_limits<double>::quiet_NaN();
    if (ctx->failure.failed()) return RGMIN_INTERNAL_ERROR;
    if (!ctx->exact_curvature) return RGMIN_INVALID_PARAMETER;
    try {
        const Eigen::VectorXd w = tensorToVec(x);
        const Eigen::VectorXd dir = tensorToVec(d);
        double exact = std::numeric_limits<double>::quiet_NaN();
        if (!ctx->holder.evaluateDirectionalCurvature(ctx->x_ind, ctx->x,
                                                      ctx->y, dir, exact) ||
            !std::isfinite(exact)) {
            return RGMIN_INVALID_PARAMETER;
        }
        *curv_out =
            exact + mapPenaltyDirectionalCurvature(w, dir, ctx->map_cfg);
        return RGMIN_SUCCESS;
    } catch (...) {
        return ctx->captureCallbackError("curvature");
    }
}

}  // namespace funcmin

#endif  // USE_RGMIN
#endif  // GPR_ML_RGMIN_OBJECTIVE_H_
