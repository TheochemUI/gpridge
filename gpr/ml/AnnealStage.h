/**
 * @file AnnealStage.h
 * @brief A global stage before the local MAP fit: anneal's communicating
 * box ensemble over the hyperparameter box.
 *
 * The local optimizers (SCG, rgmin) descend from the warm start into the
 * nearest basin of the MAP objective. The objective over log length
 * scales is multimodal, and a band that refits every outer returns to the
 * same wrong basin each time. The stage runs anneal's box ensemble from the
 * warm start: several replicas over a finite box around it, a shared
 * minimum ledger, and a well-tempered coverage field (metadynamics on the
 * box: every evaluated region receives a Gaussian deposit in objective
 * units, shared between the replicas) that keeps the chains out of visited
 * regions. The best point found seeds the local optimizer, which owns the
 * final stationarity. The objective and gradient are the same callbacks
 * the rgmin fit uses, so the stage costs one covariance assembly and
 * factorization per evaluation, on the subset the fit runs on.
 */
#ifndef GPR_ML_ANNEAL_STAGE_H_
#define GPR_ML_ANNEAL_STAGE_H_

#ifdef USE_ANNEAL

#include <anneal-core.h>
#include <rgmin.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "MapObjective.h"
#include "RgminAbi.h"
#include "RgminObjective.h"

namespace funcmin {

struct AnnealStageSettings {
    /// Combined objective and gradient work units; zero disables the stage.
    std::size_t budget = 0;
    /// Chains that divide the budget.
    std::size_t replicas = 4;
    /// Seed of the deterministic driver.
    std::uint64_t seed = 0;
    /// Half-width of the box around the warm start in log parameters: a
    /// factor exp(half_width) either way, intersected with the MAP box.
    double box_halfwidth = std::log(8.0);
    /// Coverage deposit height in objective units (nats) and radius in
    /// normalized box distance; the anneal defaults.
    double coverage_height = 0.1;
    double coverage_radius = 0.05;
};

struct AnnealStageReport {
    bool ran = false;
    bool failed = false;
    double start_value = std::numeric_limits<double>::quiet_NaN();
    double value = std::numeric_limits<double>::quiet_NaN();
    std::size_t evaluations = 0;
    std::size_t gradients = 0;
    std::size_t hops = 0;
    /// The stage moved the parameters: its best point lies below the start.
    bool improved = false;
};

/// The rgmin callbacks under anneal's signature: the status values the
/// callbacks return (success, invalid parameter, internal error) coincide.
static_assert(static_cast<int>(RGMIN_SUCCESS) ==
                      static_cast<int>(anneal::ANNEAL_SUCCESS) &&
                  static_cast<int>(RGMIN_INVALID_PARAMETER) ==
                      static_cast<int>(anneal::ANNEAL_INVALID_PARAMETER) &&
                  static_cast<int>(RGMIN_INTERNAL_ERROR) ==
                      static_cast<int>(anneal::ANNEAL_INTERNAL_ERROR),
              "rgmin and anneal status values must coincide");
template <typename Ctx>
anneal::anneal_status_t annealEval(void* user,
                                   const DLManagedTensorVersioned* x,
                                   double* value_out) noexcept
{
    return static_cast<anneal::anneal_status_t>(
        static_cast<int>(rgminEval<Ctx>(user, x, value_out)));
}

template <typename Ctx>
anneal::anneal_status_t annealGrad(void* user,
                                   const DLManagedTensorVersioned* x,
                                   DLManagedTensorVersioned* grad_out) noexcept
{
    return static_cast<anneal::anneal_status_t>(
        static_cast<int>(rgminGrad<Ctx>(user, x, grad_out)));
}

/// Run the stage from `w` and leave the best point in `w` when it lies
/// below the start; otherwise `w` is unchanged. A coordinate pinned by the
/// MAP box (lower == upper) keeps its value.
template <typename ClassName, typename FuncName>
AnnealStageReport annealMapStage(
    const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, Eigen::VectorXd& w, ClassName& holder,
    FuncName func, const MapObjectiveConfig& map_cfg,
    const Eigen::VectorXd& box_lo, const Eigen::VectorXd& box_hi,
    const AnnealStageSettings& settings, int report_level)
{
    AnnealStageReport report;
    const Eigen::Index n = w.size();
    if (settings.budget == 0 || n == 0 || !w.allFinite()) return report;
    Eigen::VectorXd lower = w.array() - settings.box_halfwidth;
    Eigen::VectorXd upper = w.array() + settings.box_halfwidth;
    const auto intersect = [&](const Eigen::VectorXd& side, bool is_lower) {
        if (side.size() == 0) return true;
        if (side.size() != n || side.array().isNaN().any()) return false;
        if (is_lower)
            lower = lower.cwiseMax(side);
        else
            upper = upper.cwiseMin(side);
        return true;
    };
    if (!intersect(box_lo, true) || !intersect(box_hi, false) ||
        !intersect(map_cfg.parameter_lower, true) ||
        !intersect(map_cfg.parameter_upper, false)) {
        report.failed = true;
        return report;
    }
    for (Eigen::Index i = 0; i < n; ++i) {
        // The start lies inside its box; a pinned coordinate stays put.
        lower(i) = std::min(lower(i), w(i));
        upper(i) = std::max(upper(i), w(i));
        if (!std::isfinite(lower(i)) || !std::isfinite(upper(i))) {
            report.failed = true;
            return report;
        }
    }
    // The amplitude ceiling holds over the box even when the start
    // stands above it; the start is then clipped to it.
    if (map_cfg.use_magn_ceiling && n > 0) {
        upper(0) = std::min(upper(0), map_cfg.max_log_magnSigma2);
        lower(0) = std::min(lower(0), upper(0));
        w(0) = std::min(w(0), upper(0));
    }
    using Ctx = RgminNlmlCtx<ClassName, FuncName>;
    Ctx ctx(x, x_ind, y, holder, func, map_cfg, false);
    ctx.trace_evaluations = report_level >= 3;
    std::vector<double> wbuf(static_cast<std::size_t>(n));
    Eigen::Map<Eigen::VectorXd>(wbuf.data(), n) = w;
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    const RgminTensorHandle xt(
        rgmin_tensor_borrow_cpu_f64(wbuf.data(), wbuf.size()));
    if (!xt) {
        report.failed = true;
        return report;
    }
    double start_value = std::numeric_limits<double>::infinity();
    if (annealEval<Ctx>(&ctx, xt.get(), &start_value) !=
        anneal::ANNEAL_SUCCESS) {
        report.failed = true;
        return report;
    }
    report.start_value = start_value;
    anneal::anneal_box_config_t config{};
    if (anneal::anneal_box_config_default(&config) != anneal::ANNEAL_SUCCESS) {
        report.failed = true;
        return report;
    }
    config.replicas = settings.replicas;
    config.budget = settings.budget;
    config.seed = settings.seed;
    config.coverage_height = settings.coverage_height;
    config.coverage_radius = settings.coverage_radius;
    anneal::anneal_box_report_t out{};
    const anneal::anneal_status_t status = anneal::anneal_box_minimize(
        &annealEval<Ctx>, &annealGrad<Ctx>, &ctx, xt.get(), lower.data(),
        upper.data(), &config, &out);
    report.ran = true;
    if (status != anneal::ANNEAL_SUCCESS || ctx.failure.failed()) {
        report.failed = true;
        if (report_level >= 1) {
            const char* message = anneal::anneal_last_error();
            std::fprintf(stderr, "Anneal stage failed: %s\n",
                         message != nullptr ? message : "unknown error");
        }
        return report;
    }
    report.value = out.value;
    report.evaluations = out.n_evals;
    report.gradients = out.n_grads;
    report.hops = out.hops;
    const Eigen::Map<const Eigen::VectorXd> best(wbuf.data(), n);
    report.improved = std::isfinite(out.value) && best.allFinite() &&
                      out.value < start_value &&
                      mapParametersInDomain(best, map_cfg);
    if (report.improved) w = best;
    return report;
}

}  // namespace funcmin

#endif  // USE_ANNEAL
#endif  // GPR_ML_ANNEAL_STAGE_H_
