// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem
// See LICENSE for details.

#ifndef GPR_ML_MAP_OBJECTIVE_H_
#define GPR_ML_MAP_OBJECTIVE_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"
#include "../prior/PriorBase.h"
#include "../prior/PriorGaussian.h"
#include "../prior/PriorSqrtt.h"
#include "../prior/PriorT.h"
#include "MapPriorBarrier.h"

namespace funcmin {

/// Inputs for the MAP prior and barrier penalty applied to the base NLML.
/// A GP fit holds this configuration fixed across solver changes.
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
    /// Opt-in log-normal on magnSigma2. Off keeps the half-Cauchy or
    /// configured half-Student-t magnitude prior. Takes precedence over
    /// use_configured_magn_prior when both are set.
    bool use_lognormal_magn_prior = false;
    gpr::PriorBase magn_prior;
    bool use_configured_lengthscale_prior = false;
    gpr::PriorBase lengthscale_prior;
    /// Log-normal lengths: median is rho0_k, variance is the shared
    /// log-variance. Off keeps the configured or Student-t length prior.
    bool use_lognormal_lengthscale_prior = false;
    double lengthscale_lognormal_s2 = 1.0;
    /// Log-normal on w(noise_index). Weight is one, not the annealed
    /// prior weight. noise_index < 0 leaves the coordinate in the length loop.
    bool use_lognormal_noise_prior = false;
    double noise_prior_mu = 0.0;
    double noise_prior_s2 = 1.0;
    Eigen::Index noise_index = -1;

    /// Per-pairtype descriptor spread rho0_k (index k aligns with w(k+1),
    /// i.e. lengthscale_rho0(0) anchors w(1), etc.), the data's own natural
    /// scale in descriptor units. Anchors the DEFAULT (weakly-informative,
    /// not use_configured_lengthscale_prior) Student-t lengthscale prior so
    /// it penalizes deviation of the DIMENSIONLESS ratio ell_k/rho0_k from 1,
    /// instead of the raw ell_k against an implicit unit-Angstrom scale.
    /// Empty (the default) falls back to the pre-anchor behaviour: every
    /// entry effectively uses rho0_k = 1, exactly reproducing the historical
    /// formula. A given index also falls back individually when its rho0_k
    /// entry is missing, non-finite, or non-positive (degenerate descriptor
    /// spread for that pairtype only).
    Eigen::VectorXd lengthscale_rho0;
    /// Weight of each parameter's prior term (empty: every weight one). A
    /// group of tied length scales shares one prior, weighted 1/k over its
    /// k members so that the penalty gradient stays equal within the group.
    Eigen::VectorXd prior_weight;
    std::vector<bool> active_parameters;
    /// Closed parameter domain, independent of the smooth prior penalties.
    /// Empty vectors impose no bounds.
    Eigen::VectorXd parameter_lower;
    Eigen::VectorXd parameter_upper;
};

/// Reject invalid trials before invoking a covariance objective. Infinite
/// endpoints leave a side unbounded; NaN or mismatched bounds are invalid.
inline bool mapParametersInDomain(const Eigen::VectorXd& w,
                                  const MapObjectiveConfig& cfg)
{
    if (!w.allFinite()) return false;
    for (const auto* bounds: {&cfg.parameter_lower, &cfg.parameter_upper}) {
        if (bounds->size() != 0 && bounds->size() != w.size()) return false;
        if (bounds->array().isNaN().any()) return false;
    }
    return (cfg.parameter_lower.size() == 0 ||
            (w.array() >= cfg.parameter_lower.array()).all()) &&
           (cfg.parameter_upper.size() == 0 ||
            (w.array() <= cfg.parameter_upper.array()).all());
}

/// Restrict the optimizer gradient while retaining the full objective and
/// covariance. Empty masks leave the complete parameter space available.
inline void projectMapGradient(const MapObjectiveConfig& cfg,
                               Eigen::VectorXd& gradient)
{
    if (cfg.active_parameters.empty()) return;
    if (cfg.active_parameters.size() !=
        static_cast<std::size_t>(gradient.size())) {
        gradient.setConstant(std::numeric_limits<double>::quiet_NaN());
        return;
    }
    for (Eigen::Index i = 0; i < gradient.size(); ++i) {
        if (!cfg.active_parameters[static_cast<std::size_t>(i)])
            gradient(i) = 0.0;
    }
}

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
    // Pure data-scale ceiling: proportional to the target's own variance
    // (c=100, see the SCG.inl call site for the Rasmussen-Williams sec.
    // 5.4.1 rationale), no absolute unit-carrying floor. Callers gate
    // whether the ceiling barrier is active at all on whether
    // signal_variance is itself data-derived (see MapObjectiveConfig::
    // use_magn_ceiling / the have_signal_variance guards in SCG.inl and
    // MapLBFGS.inl); a non-positive signal_variance here is never read by
    // applyMapPenalty because use_magn_ceiling is false in that case.
    return std::log(100.0 * signal_variance);
}

/// Preserve a feasible warm start. An amplitude outside the fitted MAP
/// domain returns to the half-Cauchy prior scale, with every other parameter
/// unchanged. The gap to the ceiling is log(100*s)-log(2*s)=log(50)>0.
inline void restoreMapAmplitudeFeasibility(Eigen::VectorXd& w,
                                           const MapObjectiveConfig& cfg)
{
    if (cfg.use_magn_ceiling && w.size() > 0 && w.allFinite() &&
        !detail::isLogBarrierInterior(cfg.max_log_magnSigma2 - w(0)) &&
        (cfg.active_parameters.empty() || cfg.active_parameters.front())) {
        w(0) = std::log(mapHalfCauchyASq(cfg.signal_variance));
    }
}

/// rho0_k lookup for w(i), i = 1..w.size()-1 (lengthscale block). Returns
/// cfg.lengthscale_rho0(i - 1) when that entry is finite and positive;
/// otherwise returns 1.0, exactly reproducing the pre-anchor Student-t prior
/// (raw ell_i in implicit unit-Angstrom-equivalent descriptor units) for
/// that index. No global on/off switch: an empty or short lengthscale_rho0
/// vector falls back index-by-index, so a partially-degenerate descriptor
/// spread (one pairtype with too few observations) only loses scale-freedom
/// for that one pairtype.
inline double mapLengthscaleRho0(const MapObjectiveConfig& cfg,
                                 Eigen::Index i) noexcept
{
    const Eigen::Index k = i - 1;
    if (k >= 0 && k < cfg.lengthscale_rho0.size()) {
        const double rho0 = cfg.lengthscale_rho0(k);
        if (std::isfinite(rho0) && rho0 > 0.0) return rho0;
    }
    return 1.0;
}

/// Standard-normal consistency constant for the median absolute deviation:
/// sigma_hat = kMadConsistencyConstant * median(abs(v - median(v))) is a
/// consistent estimator of the standard deviation of an underlying normal
/// (Ruppert, "Statistics and Finance", 2004, sec 3.2).
inline constexpr double kMadConsistencyConstant = 1.4826;

/// Median of a vector, sorting in place (even-length: mean of the two
/// middle elements).
inline double mapMedianInPlace(std::vector<double>& v) noexcept
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size();
    return (m % 2) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
}

/// Robust (MAD-based) variance of a data block: sigma_robust =
/// kMadConsistencyConstant * median(abs(v - median(v))), var = sigma_robust^2.
/// Falls back to the plain sample variance when the MAD is degenerate (block
/// constant or empty), matching the un-robust estimator in that limit.
inline double mapRobustMadVariance(const Eigen::VectorXd& block)
{
    const Eigen::Index n = block.size();
    if (n == 0) return 0.0;

    std::vector<double> sorted(block.data(), block.data() + n);
    const double med = mapMedianInPlace(sorted);

    std::vector<double> abs_dev(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i)
        abs_dev[static_cast<std::size_t>(i)] = std::abs(block(i) - med);
    const double mad = mapMedianInPlace(abs_dev);

    const double sigma_robust = kMadConsistencyConstant * mad;
    const double robust_var = sigma_robust * sigma_robust;
    if (std::isfinite(robust_var) && robust_var > 0.0) return robust_var;

    const double mean = block.mean();
    return (block.array() - mean).square().mean();
}

/// Force-implied signal-variance floor from the SExpAt kernel Hessian
/// identity Var[dE/dc] = sf2 * sum_p (dd_p/dc)^2 / l_p^2 for descriptors
/// d_p = 1/r_p (verified symbolically in
/// tests/symbolic/test_sexpat_force_variance.py). The exact chain rule gives
/// dd_p/dc = -Delta_c / r_p^3 for a single Cartesian coordinate c of one of
/// the pair's two atoms (Delta_c the corresponding coordinate difference),
/// so abs(dd_p/dc) <= 1/r_p^2, tight when the pair lies along c.
///
/// SCG anchor time has the training Cartesian coordinates (the energy block
/// of x, rows [0, n_e), columns [0, x.cols()-1) once the trailing
/// block-index column is dropped -- see
/// AuxiliaryFunctionality::assembleMatrixOfRepetitiveCoordinates) and the
/// current lengthscales (w(i) = log(l_i), i = 1..P), but not the
/// pairtype-to-atom-pair map (that lives in AtomsConfiguration, only
/// available at the covariance-function layer), so the true l_p for each
/// atom pair is unknown here. J_med decouples the sum into two robust
/// medians instead: the median inverse-lengthscale-squared over the current
/// pairtypes, times the squared median of the tight per-pair bound 1/r_p^2
/// over every atom pair and every training row in the energy block.
inline double mapForceImpliedSignalVariance(const gpr::EigenMatrix& x,
                                            Eigen::Index n_e,
                                            const Eigen::VectorXd& y,
                                            const Eigen::VectorXd& w)
{
    if (w.size() < 2 || x.cols() < 2) return 0.0;
    if (n_e <= 0 || n_e >= y.size() || n_e > x.rows()) return 0.0;

    const Eigen::Index dof =
        x.cols() - 1;  // Cartesian dims; last col = block index
    const Eigen::Index n_atoms = dof / 3;
    if (n_atoms < 2 || dof % 3 != 0) return 0.0;

    std::vector<double> inv_l2;
    inv_l2.reserve(static_cast<std::size_t>(w.size() - 1));
    for (Eigen::Index i = 1; i < w.size(); ++i) {
        const double l = std::exp(w(i));
        if (l > 0.0 && std::isfinite(l)) inv_l2.push_back(1.0 / (l * l));
    }
    if (inv_l2.empty()) return 0.0;

    std::vector<double> inv_r2;
    inv_r2.reserve(static_cast<std::size_t>(n_e) *
                   static_cast<std::size_t>(n_atoms) *
                   static_cast<std::size_t>(n_atoms - 1) / 2);
    for (Eigen::Index row = 0; row < n_e; ++row) {
        for (Eigen::Index i = 0; i < n_atoms - 1; ++i) {
            for (Eigen::Index j = i + 1; j < n_atoms; ++j) {
                double r2 = 0.0;
                for (Eigen::Index c = 0; c < 3; ++c) {
                    const double delta = x(row, 3 * i + c) - x(row, 3 * j + c);
                    r2 += delta * delta;
                }
                if (r2 > 0.0 && std::isfinite(r2)) inv_r2.push_back(1.0 / r2);
            }
        }
    }
    if (inv_r2.empty()) return 0.0;

    const double med_inv_l2 = mapMedianInPlace(inv_l2);
    const double med_inv_r2 = mapMedianInPlace(inv_r2);
    const double j_med = med_inv_l2 * med_inv_r2 * med_inv_r2;
    if (!(j_med > 0.0) || !std::isfinite(j_med)) return 0.0;

    const double grad_mad_var = mapRobustMadVariance(y.tail(y.size() - n_e));
    if (!std::isfinite(grad_mad_var) || grad_mad_var <= 0.0) return 0.0;

    return grad_mad_var / j_med;
}

/// Force-aware signal-variance anchor for the magnSigma2 prior and ceiling.
/// The GP trains on energies AND gradients under one shared amplitude; an
/// energy-channel robust variance is blind to the force scale the kernel must
/// also represent, so the half-Cauchy prior scale and the ceiling built from
/// it (mapMaxLogMagnSigma2) can pin magnSigma2 below what the observed force
/// residuals need to be representable as posterior uncertainty. The anchor
/// takes the larger of the energy-block MAD variance and the force-implied
/// floor (mapForceImpliedSignalVariance), then floors at 1e-6 so a
/// degenerate (all-equal) target block never yields a zero or negative
/// ceiling.
inline double mapRobustSignalVarianceAnchor(const gpr::EigenMatrix& x,
                                            Eigen::Index n_e,
                                            const Eigen::VectorXd& y,
                                            const Eigen::VectorXd& w)
{
    const double energy_var = mapRobustMadVariance(y.head(n_e));
    const double force_var = mapForceImpliedSignalVariance(x, n_e, y, w);
    return std::max(std::max(energy_var, force_var), 1e-6);
}

/// Prior weight for the bayesian prior terms. Barrier terms always use
/// barrier_strength regardless of weight_mode.
inline double mapBayesPriorWeight(const MapObjectiveConfig& cfg) noexcept
{
    if (cfg.weight_mode == gpr::MapPriorWeightMode::Full) return 1.0;
    return cfg.barrier_strength;
}

inline bool mapLogNormalMagnPriorActive(const MapObjectiveConfig& cfg) noexcept
{
    return cfg.use_lognormal_magn_prior && cfg.magn_prior.getS2() > 0.0 &&
           std::isfinite(cfg.magn_prior.getS2()) &&
           std::isfinite(cfg.magn_prior.getMu());
}

inline bool mapMagnPriorActive(const MapObjectiveConfig& cfg) noexcept
{
    return cfg.use_configured_magn_prior && cfg.magn_prior.getNu() > 0.0 &&
           cfg.magn_prior.getS2() > 0.0;
}

inline double mapPriorWeight(const MapObjectiveConfig& cfg, Eigen::Index i,
                             Eigen::Index count) noexcept
{
    if (cfg.prior_weight.size() != count) return 1.0;
    const double weight = cfg.prior_weight(i);
    return std::isfinite(weight) && weight >= 0.0 ? weight : 1.0;
}

inline bool mapLengthscalePriorActive(const MapObjectiveConfig& cfg) noexcept
{
    return cfg.use_configured_lengthscale_prior &&
           cfg.lengthscale_prior.getS2() > 0.0;
}

inline bool mapLogNormalLengthscalePriorActive(
    const MapObjectiveConfig& cfg) noexcept
{
    return cfg.use_lognormal_lengthscale_prior &&
           cfg.lengthscale_lognormal_s2 > 0.0 &&
           std::isfinite(cfg.lengthscale_lognormal_s2);
}

inline bool mapLogNormalNoisePriorActive(const MapObjectiveConfig& cfg) noexcept
{
    return cfg.use_lognormal_noise_prior && cfg.noise_index >= 0 &&
           cfg.noise_prior_s2 > 0.0 && std::isfinite(cfg.noise_prior_s2) &&
           std::isfinite(cfg.noise_prior_mu);
}

inline bool mapCoordinateIsNoise(const MapObjectiveConfig& cfg,
                                 Eigen::Index i) noexcept
{
    return mapLogNormalNoisePriorActive(cfg) && i == cfg.noise_index;
}

/// Gaussian penalty on a log-coordinate. `direction` is the component of a
/// curvature probe; pass zero when only the value and gradient are wanted.
inline void addLogSpaceGaussianPenalty(double value, double mu, double s2,
                                       double weight, double& energy,
                                       double* gradient, double direction,
                                       double* curvature) noexcept
{
    if (!(s2 > 0.0) || !(weight > 0.0) || !std::isfinite(value) ||
        !std::isfinite(mu) || !std::isfinite(s2))
        return;
    const double delta = value - mu;
    energy += weight * (0.5 * std::log(2.0 * M_PI * s2) +
                        0.5 * delta * delta / s2);
    if (gradient != nullptr) *gradient += weight * delta / s2;
    if (curvature != nullptr) *curvature += weight * direction * direction / s2;
}

/// Fill MapObjectiveConfig prior fields and weight mode from SCG/MapLBFGS
/// optimizer settings (populated by Optimize.cpp / unit tests).
inline void mapConfigFromSettings(const gpr::ScgOptimizationSettings& settings,
                                  MapObjectiveConfig& cfg)
{
    cfg.weight_mode = settings.map_prior_weight_mode;
    cfg.active_parameters = settings.active_parameters;
    cfg.use_tail_lower_barrier = settings.use_tail_lower_barrier;
    cfg.tail_lower_barrier = settings.tail_lower_barrier;
    cfg.use_lognormal_magn_prior = settings.map_use_lognormal_magn_prior;
    cfg.use_configured_magn_prior = settings.map_use_configured_magn_prior;
    if (cfg.use_lognormal_magn_prior || cfg.use_configured_magn_prior) {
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
    cfg.use_lognormal_lengthscale_prior =
        settings.map_use_lognormal_lengthscale_prior;
    cfg.lengthscale_lognormal_s2 = settings.map_lengthscale_lognormal_s2;
    cfg.use_lognormal_noise_prior = settings.map_use_lognormal_noise_prior;
    cfg.noise_prior_mu = settings.map_noise_prior_mu;
    cfg.noise_prior_s2 = settings.map_noise_prior_s2;
    cfg.noise_index = settings.map_noise_index;
}

/// Build the objective once from the observations and initial parameters.
/// The raw MapLBFGS entry point supports its joint-target variance convention;
/// GP fits use the robust energy and force anchor with every minimizer.
inline MapObjectiveConfig makeMapObjectiveConfig(
    const gpr::EigenMatrix& x, const Eigen::VectorXd& y,
    const Eigen::VectorXd& w, double current_barrier_strength,
    const Eigen::VectorXd& lengthscale_rho0,
    const gpr::ScgOptimizationSettings& settings,
    bool robust_signal_anchor = true)
{
    MapObjectiveConfig cfg;
    if (y.size() > 0) {
        if (robust_signal_anchor) {
            const Eigen::Index columns = x.cols();
            Eigen::Index energies = columns > 0 ? y.size() / columns : 0;
            if (!(energies > 0 && energies < y.size() &&
                  energies * columns == y.size()))
                energies = y.size();
            cfg.signal_variance =
                mapRobustSignalVarianceAnchor(x, energies, y, w);
            cfg.use_magn_ceiling = std::isfinite(cfg.signal_variance) &&
                                   cfg.signal_variance > 1e-6;
        } else {
            const double variance = (y.array() - y.mean()).square().mean();
            cfg.signal_variance = std::max(variance, 1e-6);
            cfg.use_magn_ceiling = std::isfinite(variance) && variance > 0.0;
        }
    }
    cfg.barrier_strength = std::min(current_barrier_strength, 0.5);
    cfg.max_log_magnSigma2 = mapMaxLogMagnSigma2(cfg.signal_variance);
    cfg.lengthscale_rho0 = lengthscale_rho0;
    mapConfigFromSettings(settings, cfg);
    return cfg;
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
    if (mapLogNormalMagnPriorActive(cfg) && std::isfinite(w(0))) {
        // log p(x) from PriorLogNormal.h, x = exp(w), plus the log
        // Jacobian +w. The exp is never formed, so a huge positive
        // amplitude (w large) stays finite:
        //   -log p_log(w) = 0.5*log(2*pi*s2) + (w - mu)^2 / (2*s2).
        const double mu = cfg.magn_prior.getMu();
        const double s2 = cfg.magn_prior.getS2();
        const double dw = w(0) - mu;
        energy += bayes_prior_weight *
                  (0.5 * std::log(2.0 * M_PI * s2) + 0.5 * dw * dw / s2);
        if (gradient != nullptr)
            (*gradient)(0) += bayes_prior_weight * (dw / s2);
    } else if (mapMagnPriorActive(cfg)) {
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
    if (mapLogNormalLengthscalePriorActive(cfg)) {
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            if (mapCoordinateIsNoise(cfg, i)) continue;
            const double weight =
                bayes_prior_weight * mapPriorWeight(cfg, i, w.size());
            double* gradi = gradient != nullptr ? &(*gradient)(i) : nullptr;
            addLogSpaceGaussianPenalty(w(i), std::log(mapLengthscaleRho0(cfg, i)),
                                       cfg.lengthscale_lognormal_s2, weight,
                                       energy, gradi, 0.0, nullptr);
        }
    } else if (mapLengthscalePriorActive(cfg)) {
        const bool use_t = cfg.lengthscale_prior.getNu() > 0.0;
        gpr::PriorT prior_t;
        gpr::PriorGaussian prior_g;
        if (use_t)
            prior_t.setParameters(cfg.lengthscale_prior);
        else
            prior_g.setParameters(cfg.lengthscale_prior);

        for (Eigen::Index i = 1; i < w.size(); ++i) {
            if (mapCoordinateIsNoise(cfg, i)) continue;
            const double ell = std::exp(w(i));
            if (!(ell > 0.0) || !std::isfinite(ell)) continue;
            const double weight =
                bayes_prior_weight * mapPriorWeight(cfg, i, w.size());
            gpr::FieldMatrixd x(1, 1);
            x(0, 0) = ell;
            const double lp = use_t ? prior_t.calculateLogPrior(x)
                                    : prior_g.calculateLogPrior(x);
            energy += weight * (-lp - w(i));
            if (gradient != nullptr) {
                const gpr::FieldMatrixd lpg =
                    use_t ? prior_t.calculateLogPriorGradient(x)
                          : prior_g.calculateLogPriorGradient(x);
                (*gradient)(i) += weight * (-lpg(0, 0) * ell - 1.0);
            }
        }
    } else {
        // Default: half-Student-t(nu=4, sigma_t^2=1) on the DIMENSIONLESS
        // ratio r = ell/rho0, r^2 = exp(2*w) / rho0^2. rho0
        // (mapLengthscaleRho0) is the per-pairtype descriptor spread -- a
        // chemistry scale, not an arbitrary unit -- so "sigma_t^2=1" is now a
        // legitimate unit scale on a dimensionless quantity instead of an
        // implicit 1-Angstrom-equivalent constant. Energy also carries the
        // log|dr/dw| - log|d(ell)/dw| correction +log(rho0): treating the
        // natural variable as r (not ell) while parameterizing in w=log(ell)
        // shifts the reparameterization Jacobian by log(rho0), which is what
        // keeps the whole prior contribution invariant when ell and rho0 are
        // rescaled by the same constant (descriptor units are arbitrary; the
        // ratio and this prior are not). rho0=1 (the no-descriptor-scale
        // fallback) makes log(rho0)=0 and r=ell, reproducing the historical
        // formula exactly.
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            if (mapCoordinateIsNoise(cfg, i)) continue;
            const double rho0 = mapLengthscaleRho0(cfg, i);
            const double r_sq = std::exp(2.0 * w(i)) / (rho0 * rho0);
            const double denom_ls = kMapStudentTNu * kMapStudentTSigmaSq + r_sq;
            const double weight =
                bayes_prior_weight * mapPriorWeight(cfg, i, w.size());
            if (denom_ls > 0.0) {
                energy +=
                    weight * (kMapStudentTNorm *
                                  std::log1p(r_sq / (kMapStudentTNu *
                                                     kMapStudentTSigmaSq)) -
                              w(i) + std::log(rho0));
                if (gradient != nullptr) {
                    (*gradient)(i) +=
                        weight *
                        ((2.0 * kMapStudentTNorm) * r_sq / denom_ls - 1.0);
                }
            }
        }
    }

    if (mapLogNormalNoisePriorActive(cfg) && cfg.noise_index < w.size()) {
        double* gradi =
            gradient != nullptr ? &(*gradient)(cfg.noise_index) : nullptr;
        addLogSpaceGaussianPenalty(w(cfg.noise_index), cfg.noise_prior_mu,
                                   cfg.noise_prior_s2, 1.0, energy, gradi, 0.0,
                                   nullptr);
    }

    if (cfg.use_magn_ceiling) {
        const double boundary_gap = cfg.max_log_magnSigma2 - w(0);
        double* grad0 = gradient != nullptr ? &(*gradient)(0) : nullptr;
        if (!detail::addLogBarrierPenalty(
                boundary_gap, -1.0, cfg.barrier_strength, energy, grad0)) {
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

    if (mapLogNormalMagnPriorActive(cfg) && std::isfinite(w(0))) {
        const double dw = w(0) - cfg.magn_prior.getMu();
        gradient(0) += bayes_prior_weight * (dw / cfg.magn_prior.getS2());
    } else if (mapMagnPriorActive(cfg)) {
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

    if (mapLogNormalLengthscalePriorActive(cfg)) {
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            if (mapCoordinateIsNoise(cfg, i)) continue;
            double ignored = 0.0;
            addLogSpaceGaussianPenalty(
                w(i), std::log(mapLengthscaleRho0(cfg, i)),
                cfg.lengthscale_lognormal_s2,
                bayes_prior_weight * mapPriorWeight(cfg, i, w.size()), ignored,
                &gradient(i), 0.0, nullptr);
        }
    } else if (mapLengthscalePriorActive(cfg)) {
        const bool use_t = cfg.lengthscale_prior.getNu() > 0.0;
        gpr::PriorT prior_t;
        gpr::PriorGaussian prior_g;
        if (use_t)
            prior_t.setParameters(cfg.lengthscale_prior);
        else
            prior_g.setParameters(cfg.lengthscale_prior);
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            if (mapCoordinateIsNoise(cfg, i)) continue;
            const double ell = std::exp(w(i));
            if (!(ell > 0.0) || !std::isfinite(ell)) continue;
            gpr::FieldMatrixd x(1, 1);
            x(0, 0) = ell;
            const gpr::FieldMatrixd lpg =
                use_t ? prior_t.calculateLogPriorGradient(x)
                      : prior_g.calculateLogPriorGradient(x);
            gradient(i) += bayes_prior_weight *
                           mapPriorWeight(cfg, i, w.size()) *
                           (-lpg(0, 0) * ell - 1.0);
        }
    } else {
        // Mirrors the applyMapPenalty default branch: r = ell/rho0, the
        // +log(rho0) energy term is a constant in w(i) so the gradient is
        // unaffected by it (see applyMapPenalty for the full derivation).
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            if (mapCoordinateIsNoise(cfg, i)) continue;
            const double rho0 = mapLengthscaleRho0(cfg, i);
            const double r_sq = std::exp(2.0 * w(i)) / (rho0 * rho0);
            const double denom_ls = kMapStudentTNu * kMapStudentTSigmaSq + r_sq;
            if (denom_ls > 0.0) {
                gradient(i) +=
                    bayes_prior_weight * mapPriorWeight(cfg, i, w.size()) *
                    ((2.0 * kMapStudentTNorm) * r_sq / denom_ls - 1.0);
            }
        }
    }

    if (mapLogNormalNoisePriorActive(cfg) && cfg.noise_index < w.size()) {
        double ignored = 0.0;
        addLogSpaceGaussianPenalty(w(cfg.noise_index), cfg.noise_prior_mu,
                                   cfg.noise_prior_s2, 1.0, ignored,
                                   &gradient(cfg.noise_index), 0.0, nullptr);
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

/// Directional curvature of the selected MAP prior and barrier terms.
/// Natural-space priors include their log-coordinate Jacobian, and tied
/// parameters carry the same prior weights as applyMapPenalty.
inline double mapPenaltyDirectionalCurvature(const Eigen::VectorXd& w,
                                             const Eigen::VectorXd& direction,
                                             const MapObjectiveConfig& cfg)
{
    if (w.size() == 0 || direction.size() != w.size()) return 0.0;

    const double bayes_prior_weight = mapBayesPriorWeight(cfg);
    const double half_cauchy_A_sq = mapHalfCauchyASq(cfg.signal_variance);
    double barrier_curvature = 0.0;

    if (mapLogNormalMagnPriorActive(cfg) && std::isfinite(w(0))) {
        barrier_curvature += bayes_prior_weight * direction(0) * direction(0) /
                             cfg.magn_prior.getS2();
    } else if (mapMagnPriorActive(cfg)) {
        const double root = std::exp(0.5 * w(0));
        const double mu = cfg.magn_prior.getMu();
        const double a = cfg.magn_prior.getNu() * cfg.magn_prior.getS2();
        const double centered = root - mu;
        const double denominator = a + centered * centered;
        const double curvature =
            0.25 * (cfg.magn_prior.getNu() + 1.0) * root *
            ((2.0 * root - mu) * a - mu * centered * centered) /
            (denominator * denominator);
        barrier_curvature +=
            bayes_prior_weight * curvature * direction(0) * direction(0);
    } else {
        const double sigma_m_sq = std::exp(w(0));
        const double denom = half_cauchy_A_sq + sigma_m_sq;
        const double half_cauchy_curv =
            denom > 0.0 ? half_cauchy_A_sq * sigma_m_sq / (denom * denom) : 0.0;
        barrier_curvature +=
            bayes_prior_weight * half_cauchy_curv * direction(0) * direction(0);
    }

    if (mapLogNormalLengthscalePriorActive(cfg)) {
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            if (mapCoordinateIsNoise(cfg, i)) continue;
            double ignored = 0.0;
            addLogSpaceGaussianPenalty(
                w(i), std::log(mapLengthscaleRho0(cfg, i)),
                cfg.lengthscale_lognormal_s2,
                bayes_prior_weight * mapPriorWeight(cfg, i, w.size()), ignored,
                nullptr, direction(i), &barrier_curvature);
        }
    } else if (mapLengthscalePriorActive(cfg)) {
        const double mu = cfg.lengthscale_prior.getMu();
        const double s2 = cfg.lengthscale_prior.getS2();
        const double nu = cfg.lengthscale_prior.getNu();
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            if (mapCoordinateIsNoise(cfg, i)) continue;
            const double ell = std::exp(w(i));
            double curvature = ell * (2.0 * ell - mu) / s2;
            if (nu > 0.0) {
                const double centered = ell - mu;
                const double a = nu * s2;
                const double denominator = a + centered * centered;
                curvature = (nu + 1.0) * ell *
                            ((2.0 * ell - mu) * a - mu * centered * centered) /
                            (denominator * denominator);
            }
            barrier_curvature += bayes_prior_weight *
                                 mapPriorWeight(cfg, i, w.size()) * curvature *
                                 direction(i) * direction(i);
        }
    } else {
        // r = ell/rho0 in place of ell (see applyMapPenalty); the constant
        // +log(rho0) energy term has zero second derivative so it drops out
        // of the curvature entirely.
        for (Eigen::Index i = 1; i < w.size(); ++i) {
            if (mapCoordinateIsNoise(cfg, i)) continue;
            const double rho0 = mapLengthscaleRho0(cfg, i);
            const double r_sq = std::exp(2.0 * w(i)) / (rho0 * rho0);
            const double denom_ls = kMapStudentTNu * kMapStudentTSigmaSq + r_sq;
            if (denom_ls > 0.0) {
                const double ls_curv = 4.0 * kMapStudentTNu * kMapStudentTNorm *
                                       kMapStudentTSigmaSq * r_sq /
                                       (denom_ls * denom_ls);
                barrier_curvature += bayes_prior_weight *
                                     mapPriorWeight(cfg, i, w.size()) *
                                     ls_curv * direction(i) * direction(i);
            }
        }
    }

    if (mapLogNormalNoisePriorActive(cfg) && cfg.noise_index < w.size() &&
        cfg.noise_index < direction.size()) {
        double ignored = 0.0;
        addLogSpaceGaussianPenalty(w(cfg.noise_index), cfg.noise_prior_mu,
                                   cfg.noise_prior_s2, 1.0, ignored, nullptr,
                                   direction(cfg.noise_index),
                                   &barrier_curvature);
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
