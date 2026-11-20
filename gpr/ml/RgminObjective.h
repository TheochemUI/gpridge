// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_OBJECTIVE_H_
#define GPR_ML_RGMIN_OBJECTIVE_H_

#ifdef USE_RGMIN

#include <rgmin.h>

#include <Eigen/Core>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "../../structures/Structures.h"
#include "MapObjective.h"
#include "NlmlCurvature.h"
#include "PhaseTimers.h"
#include "RgminAbi.h"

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

/// Dense row-major tensor view used by the analytic Newton callback.
inline Eigen::Map<
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
tensorToMatrix(DLManagedTensorVersioned* tensor, Eigen::Index rows,
               Eigen::Index cols)
{
    auto* values = reinterpret_cast<double*>(
        static_cast<uint8_t*>(tensor->dl_tensor.data) +
        static_cast<std::size_t>(tensor->dl_tensor.byte_offset));
    return {values, rows, cols};
}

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
    struct Sample {
        Eigen::VectorXd w;
        Eigen::VectorXd gradient;
        double energy = 0.0;
        std::size_t objective_work = 0;
        bool holder_called = false;
        bool valid = false;

        [[nodiscard]] bool retainable() const
        {
            return valid && w.allFinite() && std::isfinite(energy) &&
                   gradient.size() == w.size() && gradient.allFinite();
        }
    };
    bool trace_evaluations = false;
    /// Set once the NLML Hessian-vector curvature callback has declined;
    /// rgmin then probes the gradient for every later curvature.
    bool hessian_vector_fallback = false;
    bool hessian_failed = false;
    RgminCallbackFailure failure;

    RgminNlmlCtx(const gpr::EigenMatrix& positions,
                 const Eigen::VectorXd& indices, const Eigen::VectorXd& targets,
                 ClassName& model, FuncName objective,
                 const MapObjectiveConfig& configuration,
                 bool use_exact_curvature, bool retain_step_samples = false,
                 std::function<bool()> stop_requested = {})
        : x(positions),
          x_ind(indices),
          y(targets),
          holder(model),
          func(objective),
          map_cfg(configuration),
          exact_curvature(use_exact_curvature),
          retain_samples_(retain_step_samples),
          seed_retained_(retain_samples_),
          stop_requested_(std::move(stop_requested))
    {
        if (func == nullptr)
            throw std::invalid_argument("rgmin requires an objective function");
        if constexpr (holder_caches_samples_) {
            if (retain_samples_) {
                if (const auto* point = holder.cachedObjectiveParameters()) {
                    holder_request_w_ = *point;
                    holder_request_ok_ = point->allFinite();
                }
            }
        }
    }

    rgmin_status_t captureCallbackError(const char* callback) noexcept
    {
        trial_.valid = false;
        retained_.valid = false;
        request_ok_ = false;
        holder_request_ok_ = false;
        physical_ok_ = false;
        seed_retained_ = false;
        return failure.capture(callback);
    }

    /// Pin only an evaluated sample; a step boundary never calls the holder.
    /// The first successful callback also pins a box-projected opening point.
    void pinAt(const Eigen::VectorXd& w)
    {
        if (!retain_samples_ || failure.failed()) return;
        if (retained_.retainable() && sameRepresentedPoint(retained_.w, w))
            return;
        retained_.valid = false;
        if (trial_.retainable() && sameRepresentedPoint(trial_.w, w))
            retained_ = trial_;
    }

    [[nodiscard]] std::size_t logicalObjectiveWork() const noexcept
    {
        return logical_work_;
    }

    [[nodiscard]] std::size_t physicalObjectiveWork() const noexcept
    {
        return physical_work_;
    }

    const Sample& evalAt(const Eigen::VectorXd& w)
    {
        if (stop_requested_ && stop_requested_())
            throw gpr::WallClockLimitReached{};
        // The budget follows a separate single-entry request cache, including
        // rejected-domain keys and numerical equality of the signs of zero.
        const bool logical_miss =
            retain_samples_ &&
            (!request_ok_ || !sameRequestPoint(request_w_, w));
        if (logical_miss) {
            request_ok_ = false;
            request_w_ = w;
        }
        bool charge_work = logical_miss;
        if constexpr (holder_caches_samples_) {
            if (holder_request_ok_ && sameRequestPoint(holder_request_w_, w))
                charge_work = false;
        }
        const Sample* sample = nullptr;
        if (trial_.valid && (retain_samples_ ? sameRepresentedPoint(trial_.w, w)
                                             : sameRequestPoint(trial_.w, w))) {
            sample = &trial_;
        } else if (retain_samples_ && retained_.valid &&
                   sameRepresentedPoint(retained_.w, w)) {
            sample = &retained_;
        }
        if (sample != nullptr) {
            if (charge_work) logical_work_ += replayWork(*sample);
        } else {
            sample = &evaluate(w, charge_work);
        }
        if (logical_miss) {
            request_ok_ = true;
            if constexpr (holder_caches_samples_) {
                // A domain rejection never enters the holder's own cache.
                if (sample->holder_called) {
                    holder_request_ok_ = sample->retainable();
                    if (holder_request_ok_) holder_request_w_ = w;
                }
            }
        }
        if (seed_retained_ && sample->retainable()) {
            retained_ = *sample;
            seed_retained_ = false;
        }
        return *sample;
    }

    /// Cached first-order values do not restore mutable posterior state.
    /// This physical evaluation is separate from the solver's request budget.
    rgmin_status_t restoreHolderAt(const Eigen::VectorXd& w) noexcept
    {
        if (failure.failed()) return RGMIN_INTERNAL_ERROR;
        if (!retain_samples_ ||
            (physical_ok_ && sameRepresentedPoint(physical_w_, w)))
            return RGMIN_SUCCESS;
        try {
            return evaluate(w, false).retainable() ? RGMIN_SUCCESS
                                                   : RGMIN_INVALID_PARAMETER;
        } catch (...) {
            return captureCallbackError("final objective");
        }
    }

private:
    // A holder with its own one-entry cache exposes its initial key and its
    // uncached timer weight. A physical cache hit cannot measure that weight.
    static constexpr bool holder_caches_samples_ =
        requires(const ClassName& model) {
            {
                model.cachedObjectiveParameters()
            } -> std::same_as<const Eigen::VectorXd*>;
            {
                ClassName::objective_cache_miss_work
            } -> std::convertible_to<std::size_t>;
        };
    const bool retain_samples_;
    bool seed_retained_;
    Sample trial_;
    Sample retained_;
    Eigen::VectorXd request_w_;
    Eigen::VectorXd holder_request_w_;
    Eigen::VectorXd physical_w_;
    bool request_ok_ = false;
    bool holder_request_ok_ = false;
    bool physical_ok_ = false;
    std::size_t logical_work_ = 0;
    std::size_t physical_work_ = 0;
    std::function<bool()> stop_requested_;

    static bool sameRequestPoint(const Eigen::VectorXd& a,
                                 const Eigen::VectorXd& b)
    {
        return a.size() == b.size() && (a - b).lpNorm<Eigen::Infinity>() == 0.0;
    }

    static bool sameRepresentedPoint(const Eigen::VectorXd& a,
                                     const Eigen::VectorXd& b)
    {
        return a.size() == b.size() && a.allFinite() && b.allFinite() &&
               (a.size() == 0 ||
                std::memcmp(
                    a.data(), b.data(),
                    static_cast<std::size_t>(a.size()) * sizeof(double)) == 0);
    }

    static std::size_t replayWork(const Sample& sample)
    {
        if constexpr (holder_caches_samples_) {
            if (sample.holder_called && sample.objective_work == 0)
                return ClassName::objective_cache_miss_work;
        }
        return sample.objective_work;
    }

    const Sample& evaluate(const Eigen::VectorXd& w, bool charge_work)
    {
        trial_.valid = false;
        trial_.w = w;
        trial_.gradient.resize(w.size());
        trial_.objective_work = 0;
        trial_.holder_called = false;
        if (!mapParametersInDomain(w, map_cfg)) {
            trial_.energy = std::numeric_limits<double>::infinity();
            trial_.gradient.setConstant(
                std::numeric_limits<double>::quiet_NaN());
            trial_.valid = true;
            return trial_;
        }
        trial_.energy = 0.0;
        gpr::EnergyAndGradient eg(trial_.energy, trial_.gradient);
        const int work_before = gpr::PhaseTimers::objective_count;
        const auto record_work = [&](bool completed) {
            const int delta = gpr::PhaseTimers::objective_count - work_before;
            trial_.objective_work =
                static_cast<std::size_t>(delta > 0 ? delta : 0);
            physical_work_ += trial_.objective_work;
            if (charge_work)
                logical_work_ +=
                    completed ? replayWork(trial_) : trial_.objective_work;
        };
        physical_ok_ = false;
        trial_.holder_called = true;
        try {
            (holder.*func)(w, x, x_ind, y, eg);
        } catch (...) {
            record_work(false);
            throw;
        }
        record_work(true);
        trial_.valid = true;
        if (retain_samples_) {
            physical_w_ = w;
            physical_ok_ = trial_.retainable();
        }
        if (trace_evaluations) {
            double value = trial_.energy;
            Eigen::VectorXd gradient = trial_.gradient;
            applyMapPenalty(w, map_cfg, value, &gradient);
            std::fprintf(stderr, "[map-evaluation] value=%.17g theta=", value);
            for (Eigen::Index i = 0; i < w.size(); ++i)
                std::fprintf(stderr, " %.17g", w(i));
            std::fprintf(stderr, " gradient=");
            for (Eigen::Index i = 0; i < gradient.size(); ++i)
                std::fprintf(stderr, " %.17g", gradient(i));
            std::fprintf(stderr, "\n");
        }
        return trial_;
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
        const auto& sample = ctx->evalAt(w);
        double energy = sample.energy;
        if (sample.gradient.size() != w.size() || !std::isfinite(energy))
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
        const auto& sample = ctx->evalAt(w);
        double energy = sample.energy;
        Eigen::VectorXd g = sample.gradient;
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
rgmin_status_t rgminEvalGrad(void* user, const DLManagedTensorVersioned* x,
                             double* value_out,
                             DLManagedTensorVersioned* grad_out) noexcept
{
    const auto value_status = rgminEval<Ctx>(user, x, value_out);
    if (value_status != RGMIN_SUCCESS) return value_status;
    return rgminGrad<Ctx>(user, x, grad_out);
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
        const auto restore_status = ctx->restoreHolderAt(w);
        if (restore_status != RGMIN_SUCCESS) return restore_status;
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

/// Curvature of the nlml_hessian_vector mode: d^T H d from the holder's exact
/// NLML Hessian-vector product plus the MAP penalty. A product that fails or
/// is not finite sets hessian_vector_fallback and answers RGMIN_UNAVAILABLE,
/// for this and every later direction; rgmin then takes the curvature from
/// its finite-difference probe, the finite_difference mode's path. An
/// exception from the holder fails the context as in rgminCurv.
template <typename Ctx>
rgmin_status_t rgminNlmlHessianVectorCurv(void* user,
                                          const DLManagedTensorVersioned* x,
                                          const DLManagedTensorVersioned* d,
                                          double* curv_out) noexcept
{
    auto* ctx = static_cast<Ctx*>(user);
    *curv_out = std::numeric_limits<double>::quiet_NaN();
    if (ctx->failure.failed()) return RGMIN_INTERNAL_ERROR;
    if (ctx->hessian_vector_fallback) return RGMIN_UNAVAILABLE;
    try {
        const Eigen::VectorXd w = tensorToVec(x);
        const Eigen::VectorXd dir = tensorToVec(d);
        double exact = std::numeric_limits<double>::quiet_NaN();
        const bool product = holderNlmlDirectionalCurvature(
            ctx->holder, ctx->x_ind, ctx->x, ctx->y, dir, exact);
        const double curvature =
            exact + mapPenaltyDirectionalCurvature(w, dir, ctx->map_cfg);
        if (!product || !std::isfinite(curvature)) {
            ctx->hessian_vector_fallback = true;
            return RGMIN_UNAVAILABLE;
        }
        *curv_out = curvature;
        return RGMIN_SUCCESS;
    } catch (...) {
        return ctx->captureCallbackError("curvature");
    }
}

/// Full exact MAP Hessian for rgmin's Newton/RFO step.  The Gaussian-process
/// holder supplies the analytic NLML Hessian; the separable MAP contribution
/// is recovered from its directional-curvature oracle on the coordinate
/// basis.  A non-finite or unavailable Hessian is deliberately an error: a
/// caller that selected Newton must observe that failed precondition rather
/// than being switched to a first-order method.
template <typename Ctx>
rgmin_status_t rgminHess(void* user, const DLManagedTensorVersioned* x,
                         DLManagedTensorVersioned* hess_out) noexcept
{
    auto* ctx = static_cast<Ctx*>(user);
    if (ctx->failure.failed()) return RGMIN_INTERNAL_ERROR;
    try {
        const Eigen::VectorXd w = tensorToVec(x);
        const Eigen::Index p = w.size();
        auto hout = tensorToMatrix(hess_out, p, p);
        hout.setConstant(std::numeric_limits<double>::quiet_NaN());
        if (!ctx->map_cfg.active_parameters.empty() &&
            ctx->map_cfg.active_parameters.size() !=
                static_cast<std::size_t>(p)) {
            ctx->hessian_failed = true;
            return RGMIN_INVALID_PARAMETER;
        }
        const auto& sample = ctx->evalAt(w);
        if (!sample.retainable()) {
            ctx->hessian_failed = true;
            return RGMIN_INVALID_PARAMETER;
        }
        const auto restore_status = ctx->restoreHolderAt(w);
        if (restore_status != RGMIN_SUCCESS) {
            ctx->hessian_failed = true;
            return restore_status;
        }
        if constexpr (requires(decltype(ctx->holder)& holder,
                               Eigen::MatrixXd& candidate) {
                          holder.assembleExactHessian(
                              ctx->x_ind, ctx->x, ctx->y, static_cast<int>(p),
                              candidate);
                      }) {
            Eigen::MatrixXd H;
            if (!ctx->holder.assembleExactHessian(ctx->x_ind, ctx->x, ctx->y,
                                                  static_cast<int>(p), H) ||
                H.rows() != p || H.cols() != p || !H.allFinite())
                return ctx->hessian_failed = true, RGMIN_INVALID_PARAMETER;
            for (Eigen::Index i = 0; i < p; ++i) {
                Eigen::VectorXd unit = Eigen::VectorXd::Zero(p);
                unit(i) = 1.0;
                const double curvature =
                    mapPenaltyDirectionalCurvature(w, unit, ctx->map_cfg);
                if (!std::isfinite(curvature))
                    return ctx->hessian_failed = true, RGMIN_INVALID_PARAMETER;
                H(i, i) += curvature;
            }
            if (!ctx->map_cfg.active_parameters.empty()) {
                for (Eigen::Index i = 0; i < p; ++i) {
                    if (ctx->map_cfg
                            .active_parameters[static_cast<std::size_t>(i)])
                        continue;
                    H.row(i).setZero();
                    H.col(i).setZero();
                    H(i, i) = 1.0;
                }
            }
            hout = H;
            return RGMIN_SUCCESS;
        } else {
            return ctx->hessian_failed = true, RGMIN_INVALID_PARAMETER;
        }
    } catch (...) {
        return ctx->captureCallbackError("Hessian");
    }
}

}  // namespace funcmin

#endif  // USE_RGMIN
#endif  // GPR_ML_RGMIN_OBJECTIVE_H_
