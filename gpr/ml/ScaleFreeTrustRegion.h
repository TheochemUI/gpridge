// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/**
 * @file ScaleFreeTrustRegion.h
 * @brief Dimensionless, self-tuning trust region for GP-accelerated NEB.
 *
 * Replaces the fixed EMD trust radius with a scale-free one:
 *   radius = tau * median_pairwise_distance(training_set),
 * tau a dimensionless O(1) constant. The pairwise distance is positively
 * homogeneous of degree 1 (every entry is a coordinate-difference norm), so the
 * median pairwise distance scales linearly with system size; the radius
 * auto-rescales per system and tau is invariant. This transposes the
 * TuRBO/LABCAT "fraction of the data spread" trust idea (arXiv:1910.01739,
 * arXiv:2311.11328) onto the band metric. The GPNEB integration anchors this to
 * the same EMD metric the drift guard uses (positions -> Coord there); this
 * module computes the metric-agnostic Euclidean median, which has the identical
 * degree-1 homogeneity the scale-free property relies on.
 *
 * The radius self-tunes by the classical/TREGO rho-ratio: grow when the
 * true-PES change exceeds 0.75x the GP-predicted change, shrink below 0.25x.
 * This carries the Shukla-2020 GP-in-classical-TR global-convergence
 * certificate (arXiv:2010.01120); TREGO 10.1007/s10898-022-01245-w.
 *
 * A restricted-variance floor (Fdez-Galvan et al.,
 * JCTC 10.1021/acs.jctc.0c01163) rejects steps whose predicted posterior sigma
 * exceeds a fraction of the largest gradient component, bounding extrapolation
 * without a hand-set distance.
 *
 * certifyFinalSaddle is a SEPARATE certificate (true-PES force + Garrido-Torres
 * all-image GP-variance envelope, PRL 122 156001). The radius gates surrogate
 * exploration only; it never certifies the saddle.
 */

#ifndef GPR_ML_SCALEFREETRUSTREGION_H_
#define GPR_ML_SCALEFREETRUSTREGION_H_

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <vector>

#include "../../backend/Macros.h"

namespace gpr {

/**
 * @brief Median of the strict-upper-triangle pairwise Euclidean row distances
 *        over a training set. Degree-1 homogeneous: median(s*X) = s*median(X).
 * @return Median pairwise distance, or 0.0 when fewer than two rows.
 */
double medianPairwiseDistance(const EigenMatrix& R_train);

/// Dimensionless knobs. All O(1) and metric-independent by construction.
struct ScaleFreeTrustConfig {
    double tau = 0.5;          ///< radius = tau * median spread (dimensionless)
    double rho_grow = 0.75;    ///< grow when rho > rho_grow (TREGO)
    double rho_shrink = 0.25;  ///< shrink when rho < rho_shrink (TREGO)
    double grow_factor = 2.0;  ///< > 1
    double shrink_factor = 0.5;  ///< 0 < shrink_factor < 1
    double radius_floor = 1.0e-6;
    double radius_ceiling = std::numeric_limits<double>::infinity();
    /// Restricted variance: accept iff sigma_pred <= kappa * max|grad comp|.
    double variance_floor_kappa = 0.1;
};

/**
 * @brief Self-tuning scale-free trust region (state = the current radius).
 */
class ScaleFreeTrustRegion {
public:
    ScaleFreeTrustRegion() = default;
    explicit ScaleFreeTrustRegion(const ScaleFreeTrustConfig& cfg) : cfg_(cfg)
    {
    }

    /// Anchor the radius to tau * spread, clamped to [floor, ceiling].
    void initFromTrainingSpread(double median_pairwise_spread);

    /// Track the growth of the training spread without erasing rho history.
    /// The region anchors when the training set is a handful of rows, so both
    /// the anchor and the floor start on a degenerate spread (the initial
    /// dimer displacement, not the geometry scale). As observations accumulate
    /// the spread grows by orders of magnitude; the radius and its floor rise
    /// with it, while shrinks below the new floor still require rho evidence
    /// against the larger region.
    void refreshTrainingSpread(double median_pairwise_spread,
                               double floor_fraction)
    {
        if (!(median_pairwise_spread > spread_) ||
            !std::isfinite(median_pairwise_spread) ||
            !(floor_fraction > 0.0) || !std::isfinite(floor_fraction)) {
            return;
        }
        spread_ = median_pairwise_spread;
        cfg_.radius_floor = std::max(cfg_.radius_floor,
                                     floor_fraction * median_pairwise_spread);
        radius_ = std::max(radius_, cfg_.radius_floor);
    }

    double radius() const
    {
        return radius_;
    }
    double spread() const
    {
        return spread_;
    }
    double tau() const
    {
        return cfg_.tau;
    }
    const ScaleFreeTrustConfig& config() const
    {
        return cfg_;
    }

    /// TREGO rho = actual_change / predicted_change. Predicted changes of
    /// magnitude <= floor are untrustworthy (rho := 0 -> shrink). Returns the
    /// updated radius.
    double updateRadiusFromRho(double actual_change, double predicted_change);

    /// Direct form: update from a precomputed rho. Deterministic:
    ///   rho > rho_grow   -> radius *= grow_factor   (clamped to ceiling)
    ///   rho < rho_shrink -> radius *= shrink_factor (clamped to floor)
    ///   otherwise        -> unchanged
    double updateRadiusFromRhoValue(double rho);

    /// Restricted-variance floor. True (acceptable, still calibrated) iff
    /// predicted_sigma <= kappa * max_grad_component.
    bool stepWithinVarianceFloor(double predicted_sigma,
                                 double max_grad_component) const;

private:
    ScaleFreeTrustConfig cfg_{};
    double radius_ = 0.0;
    double spread_ = 0.0;
};

/// Final-saddle certificate, split from the exploration radius.
struct SaddleCertificate {
    bool force_ok = false;     ///< true-PES saddle force < conv_tol
    bool variance_ok = false;  ///< all-image posterior var <= envelope
    bool certified = false;    ///< force_ok && variance_ok
};

/**
 * @brief Certify the converged saddle on observable quantities only: the
 * true-PES climbing-image force below conv_tol AND every per-image posterior
 * variance under the envelope (Garrido-Torres ML-NEB stop, PRL 122 156001). The
 * trust radius does NOT appear here -- a low force at one image with high
 * variance elsewhere is an un-converged band, not a saddle.
 */
SaddleCertificate certifyFinalSaddle(
    double true_pes_saddle_force, double conv_tol,
    const std::vector<double>& per_image_variance, double variance_envelope);

}  // namespace gpr

#endif  // GPR_ML_SCALEFREETRUSTREGION_H_
