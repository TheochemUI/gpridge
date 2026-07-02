// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem
// See LICENSE for details.

#ifndef GPR_ML_MAP_OBJECTIVE_H_
#define GPR_ML_MAP_OBJECTIVE_H_

#include <cmath>
#include <cstdint>
#include <limits>

#include <Eigen/Dense>

#include "../../structures/Structures.h"
#include "../prior/PriorBase.h"
#include "../prior/PriorGaussian.h"
#include "../prior/PriorSqrtt.h"
#include "../prior/PriorT.h"
#include "MapPriorBarrier.h"

namespace funcmin {

/// Inputs for the shared MAP prior + barrier penalty applied on top of the
/// base NLML energy/gradient. Callers compute signal_variance themselves
/// (SCG uses robust MAD; MapLBFGS uses plain variance) so each optimizer keeps
/// the annealed default path identical to its local signal-scale convention.
struct MapObjectiveConfig {
    double signal_variance = 1.0;
    /// Already capped with min(current_barrier_strength, 0.5) by the caller.
    double barrier_strength = 0.0;
    bool use_magn_ceiling = false;
    double max_log_magnSigma2 = 0.0;
    bool use_tail_lower_barrier = false;
    double tail_lower_barrier = -std::numeric_limits<double>::infinity();
    gpr::MapPriorWeightMode weight_mode = gpr::MapPriorWeightMode::Annealed;

    /// Optional configured prior parameters. When use_* is true and the
    /// corresponding scale/df are positive, the shared objective applies the
    /// gpr::prior hierarchy; otherwise the weakly-informative defaults apply.
    bool use_configured_magn_prior = false;
    gpr::PriorBase magn_prior;
    bool use_configured_lengthscale_prior = false;
    gpr::PriorBase lengthscale_prior;
};

/// Weakly-informative Student-t hyperparameters on lengthscales.
inline constexpr double kMapStudentTNu = 4.0;
inline constexpr double kMapStudentTSigmaSq = 1.0;
inline constexpr double kMapStudentTNorm = 0.5 * (kMapStudentTNu + 1.0);

inline double mapHalfCauchyASq(double signal_variance) noexcept
{
    return 2.0 * signal_variance;
}

inline double mapMaxLogMagnSigma2(double signal_variance) noexcept
{
    return std::max(std::log(2.0), std::log(100.0 * signal_variance));
}

/// Prior weight for the bayesian prior terms. Barrier terms always use
/// barrier_strength regardless of weight_mode.
inline double mapBayesPriorWeight(const MapObjectiveConfig& cfg) noexcept
{
    if (cfg.weight_mode == gpr::MapPriorWeightMode::Full) return 1.0;
    return cfg.barrier_strength;
}

inline bool mapMagnPriorActive(const MapObjectiveConfig& cfg) noexcept
{
    return cfg.use_configured_magn_prior && cfg.magn_prior.getNu() > 0.0 &&
           cfg.magn_prior.getS2() > 0.0;
}

inline bool mapLengthscalePriorActive(const MapObjectiveConfig& cfg) noexcept
{
    return cfg.use_configured_lengthscale_prior &&
           cfg.lengthscale_prior.getS2() > 0.0;
}

/// Fill MapObjectiveConfig prior fields and weight mode from SCG/MapLBFGS
/// optimizer settings (populated by Optimize.cpp / unit tests).
inline void mapConfigFromSettings(const gpr::ScgOptimizationSettings& settings,
                                  MapObjectiveConfig& cfg)
{
    cfg.weight_mode = settings.map_prior_weight_mode;
    cfg.use_tail_lower_barrier = settings.use_tail_lower_barrier;
    cfg.tail_lower_barrier = settings.tail_lower_barrier;
    cfg.use_configured_magn_prior = settings.map_use_configured_magn_prior;
    if (cfg.use_configured_magn_prior) {
        cfg.magn_prior.setMu(settings.map_magn_prior_mu);
        cfg.magn_prior.setS2(settings.map_magn_prior_s2);
        cfg.magn_prior.setNu(settings.map_magn_prior_nu);
    }
    cfg.use_configured_lengthscale_prior =
        settings.map_use_configured_lengthscale_prior;
    if (cfg.use_configured_lengthscale_prior) {
        cfg.lengthscale_prior.setMu(settings.map_lengthscale_prior_mu);
        cfg.lengthscale_prior.setS2(settings.map_lengthscale_prior_s2);
        cfg.lengthscale_prior.setNu(settings.map_lengthscale_prior_nu);
    }
}

/// Apply MAP prior penalties (energy + optional gradient) and log-barriers.
/// Energy is assumed to already hold the base NLML. On barrier violation sets
/// energy to +inf; when gradient is non-null, zeros it on tail-barrier failure.
inline void applyMapPenalty(const Eigen::VectorXd& w,
                            const MapObjectiveConfig& cfg, double& energy,
                            Eigen::VectorXd* gradient)
{
    if (!std::isfinite(energy)) {
        if (gradient != nullptr) gradient->setZero();
        return;
    }
    if (w.size() == 0) return;

    const double bayes_prior_weight = mapBayesPriorWeight(cfg);
    const double half_cauchy_A_sq = mapHalfCauchyASq(cfg.signal_variance);

    // --- magnitude prior on w(0) = log(magnSigma2) ---
    if (mapMagnPriorActive(cfg)) {
        // PriorSqrtt on natural-space magnSigma2, reparameterised to log space
        // with Jacobian log p_log(w) = log p_nat(exp(w)) + w.
        gpr::PriorSqrtt prior_sqrtt;
        prior_sqrtt.setParameters(cfg.magn_prior);
        const double magn = std::exp(w(0));
        if (magn > 0.0 && std::isfinite(magn)) {
            gpr::FieldMatrixd x(1, 1);
            x(0, 0) = magn;
            const double lp = prior_sqrtt.calculateLogPrior(x);
            energy += bayes_prior_weight * (-lp - w(0));
            if (gradient != nullptr) {
                const gpr::FieldMatrixd lpg =
                    prior_sqrtt.calculateLogPriorGradient(x);
                (*gradient)(0) +=
                    bayes_prior_weight * (-lpg(0, 0) * magn - 1.0);
            }
        }
    } else {
        // Default: half-Cauchy C+(0, A) on sigma_m = sqrt(magnSigma2),
        // log-space Jacobian -0.5 * w.
        const double sigma_m_sq = std::exp(w(0));
        const double denom = half_cauchy_A_sq + sigma_m_sq;
        if (denom > 0.0) {
            energy += bayes_prior_weight *
                      (std::log1p(sigma_m_sq / half_cauchy_A_sq) - 0.5 * w(0));
            if (gradient != nullptr) {
                (*gradient)(0) +=
                    bayes_prior_weight * (sigma_m_sq / denom - 0.5);
            }
        }
    }

    // --- lengthscale priors on w(i) = log(ell_i), i >= 1 ---
    if (mapLengthscalePriorActive(cfg)) {
        const bool use_t = cfg.lengthscale_prior.getNu() > 0.0;
        gpr::PriorT prior_t;
        gpr::PriorGaussian prior_g;
        if (use_t)
            prior_t.setParameters(cfg.lengthscale_prior);
        else
            prior_g.setParameters(cfg.lengthscale_prior);

        for (Eigen::Index i = 1; i < w.size(); ++i) {
            const double ell = std::exp(w(i));
            if (!(ell > 0.0) || !std::isfinite(ell)) continue;
            gpr::FieldMatrixd x(1, 1);
            x(0, 0) = ell;
            const double lp = use_t ? prior_t.calculateLogPrior(x)
                                    : prior_g.calculateLogPrior(x);
            energy += bayes_prior_weight * (-lp - w(i));
            if (gradient != nullptr) {
                const gpr::FieldMatrixd lpg =
                    use_t ? prior_t.calculateLogPriorGradient(x)
                          : prior_g.calculateLogPriorGradient(x);
                (*gradient)(i) +=
                    bayes_prior_weight * (-lpg(0, 0) * ell - 1.0);
            }
        }
    } else {
        // Default: Student-t(nu=4, sigma_t^2=1) on ell^2 = exp(2*w),
        // log-space Jacobian -w.
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            const double ell_sq = std::exp(2.0 * w(i));
            const double denom_ls =
                kMapStudentTNu * kMapStudentTSigmaSq + ell_sq;
            if (denom_ls > 0.0) {
                energy +=
                    bayes_prior_weight *
                    (kMapStudentTNorm *
                         std::log1p(ell_sq /
                                    (kMapStudentTNu * kMapStudentTSigmaSq)) -
                     w(i));
                if (gradient != nullptr) {
                    (*gradient)(i) +=
                        bayes_prior_weight *
                        ((2.0 * kMapStudentTNorm) * ell_sq / denom_ls - 1.0);
                }
            }
        }
    }

    if (cfg.use_magn_ceiling) {
        const double boundary_gap = cfg.max_log_magnSigma2 - w(0);
        double* grad0 = gradient != nullptr ? &(*gradient)(0) : nullptr;
        if (!detail::addLogBarrierPenalty(boundary_gap, -1.0,
                                          cfg.barrier_strength, energy,
                                          grad0)) {
            energy = std::numeric_limits<double>::infinity();
        }
    }

    if (!std::isfinite(energy)) return;

    if (cfg.use_tail_lower_barrier && w.size() > 1) {
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            const double gap = w(i) - cfg.tail_lower_barrier;
            double* gradi = gradient != nullptr ? &(*gradient)(i) : nullptr;
            if (!detail::addLogBarrierPenalty(gap, 1.0, cfg.barrier_strength,
                                              energy, gradi)) {
                energy = std::numeric_limits<double>::infinity();
                if (gradient != nullptr) gradient->setZero();
                return;
            }
        }
    }
}

/// Gradient-only MAP prior + barrier contributions (MapLBFGS path that reuses
/// an accepted energy probe). Returns false and zeros gradient on barrier
/// failure or non-finite result.
inline bool applyMapPenaltyGradient(const Eigen::VectorXd& w,
                                    const MapObjectiveConfig& cfg,
                                    Eigen::VectorXd& gradient)
{
    if (gradient.size() != w.size() || w.size() == 0) return false;

    const double bayes_prior_weight = mapBayesPriorWeight(cfg);
    const double half_cauchy_A_sq = mapHalfCauchyASq(cfg.signal_variance);

    if (mapMagnPriorActive(cfg)) {
        gpr::PriorSqrtt prior_sqrtt;
        prior_sqrtt.setParameters(cfg.magn_prior);
        const double magn = std::exp(w(0));
        if (magn > 0.0 && std::isfinite(magn)) {
            gpr::FieldMatrixd x(1, 1);
            x(0, 0) = magn;
            const gpr::FieldMatrixd lpg =
                prior_sqrtt.calculateLogPriorGradient(x);
            gradient(0) += bayes_prior_weight * (-lpg(0, 0) * magn - 1.0);
        }
    } else {
        const double sigma_m_sq = std::exp(w(0));
        const double denom = half_cauchy_A_sq + sigma_m_sq;
        if (denom > 0.0) {
            gradient(0) += bayes_prior_weight * (sigma_m_sq / denom - 0.5);
        }
    }

    if (mapLengthscalePriorActive(cfg)) {
        const bool use_t = cfg.lengthscale_prior.getNu() > 0.0;
        gpr::PriorT prior_t;
        gpr::PriorGaussian prior_g;
        if (use_t)
            prior_t.setParameters(cfg.lengthscale_prior);
        else
            prior_g.setParameters(cfg.lengthscale_prior);
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            const double ell = std::exp(w(i));
            if (!(ell > 0.0) || !std::isfinite(ell)) continue;
            gpr::FieldMatrixd x(1, 1);
            x(0, 0) = ell;
            const gpr::FieldMatrixd lpg =
                use_t ? prior_t.calculateLogPriorGradient(x)
                      : prior_g.calculateLogPriorGradient(x);
            gradient(i) += bayes_prior_weight * (-lpg(0, 0) * ell - 1.0);
        }
    } else {
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            const double ell_sq = std::exp(2.0 * w(i));
            const double denom_ls =
                kMapStudentTNu * kMapStudentTSigmaSq + ell_sq;
            if (denom_ls > 0.0) {
                gradient(i) +=
                    bayes_prior_weight *
                    ((2.0 * kMapStudentTNorm) * ell_sq / denom_ls - 1.0);
            }
        }
    }

    if (cfg.use_magn_ceiling) {
        const double boundary_gap = cfg.max_log_magnSigma2 - w(0);
        double ignored_energy = 0.0;
        double* grad0 = &gradient(0);
        if (!detail::addLogBarrierPenalty(boundary_gap, -1.0,
                                          cfg.barrier_strength, ignored_energy,
                                          grad0)) {
            gradient.setZero();
            return false;
        }
    }

    if (cfg.use_tail_lower_barrier && w.size() > 1) {
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            const double gap = w(i) - cfg.tail_lower_barrier;
            double ignored_energy = 0.0;
            double* gradi = &gradient(i);
            if (!detail::addLogBarrierPenalty(gap, 1.0, cfg.barrier_strength,
                                              ignored_energy, gradi)) {
                gradient.setZero();
                return false;
            }
        }
    }

    return gradient.allFinite();
}

/// Directional curvature of the default MAP prior + barrier terms along
/// @p direction (SCG exact-curvature path). When configured priors are active
/// the default closed-form prior curvature is omitted (data term + barriers
/// only) so the Hessian contribution stays consistent with the active prior.
inline double mapPenaltyDirectionalCurvature(const Eigen::VectorXd& w,
                                             const Eigen::VectorXd& direction,
                                             const MapObjectiveConfig& cfg)
{
    if (w.size() == 0 || direction.size() != w.size()) return 0.0;

    const double bayes_prior_weight = mapBayesPriorWeight(cfg);
    const double half_cauchy_A_sq = mapHalfCauchyASq(cfg.signal_variance);
    double barrier_curvature = 0.0;

    if (!mapMagnPriorActive(cfg)) {
        const double sigma_m_sq = std::exp(w(0));
        const double denom = half_cauchy_A_sq + sigma_m_sq;
        const double half_cauchy_curv =
            denom > 0.0 ? half_cauchy_A_sq * sigma_m_sq / (denom * denom)
                        : 0.0;
        barrier_curvature += bayes_prior_weight * half_cauchy_curv *
                             direction(0) * direction(0);
    }

    if (!mapLengthscalePriorActive(cfg)) {
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            const double ell_sq = std::exp(2.0 * w(i));
            const double denom_ls =
                kMapStudentTNu * kMapStudentTSigmaSq + ell_sq;
            if (denom_ls > 0.0) {
                const double ls_curv =
                    4.0 * kMapStudentTNu * kMapStudentTNorm *
                    kMapStudentTSigmaSq * ell_sq / (denom_ls * denom_ls);
                barrier_curvature += bayes_prior_weight * ls_curv *
                                     direction(i) * direction(i);
            }
        }
    }

    if (cfg.use_magn_ceiling) {
        const double boundary_gap = cfg.max_log_magnSigma2 - w(0);
        barrier_curvature += detail::logBarrierDirectionalCurvature(
            boundary_gap, -direction(0), cfg.barrier_strength);
    }
    if (cfg.use_tail_lower_barrier && w.size() > 1) {
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            const double gap = w(i) - cfg.tail_lower_barrier;
            barrier_curvature += detail::logBarrierDirectionalCurvature(
                gap, direction(i), cfg.barrier_strength);
        }
    }

    return barrier_curvature;
}

}  // namespace funcmin

#endif  // GPR_ML_MAP_OBJECTIVE_H_
