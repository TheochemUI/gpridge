// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/**
 * @file ScaleFreeTrustRegion.h
 * @brief Dimensionless, self-tuning trust region for GP-accelerated NEB.
 *
 * The initial radius is tau times the median training-set distance.
 * Under uniform coordinate scaling a degree-one homogeneous metric gives
 * the same scaling of this radius. This is a change of physical units,
 * not a statement about increasing the number of atoms.
 *
 * The caller supplies a model-agreement ratio for radius adaptation.
 * Sharing update constants with a trust-region method does not establish
 * that method's global-convergence assumptions for a NEB or dimer search.
 *
 * The optional variance check bounds exploratory proposals. The separate
 * force and Hessian-index checks determine molecular saddle acceptance.
 */

#ifndef GPR_ML_SCALEFREETRUSTREGION_H_
#define GPR_ML_SCALEFREETRUSTREGION_H_

#include <Eigen/Dense>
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

    /// Raise the ceiling. A later spread initialization can then reach it.
    void raiseCeiling(double ceiling);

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
 * @brief Combined force and variance criterion for callers that request it.
 * The variance envelope is an optional exploration condition. A physical
 * saddle additionally requires an independent assessment of its Hessian
 * index; neither this helper nor a trust radius establishes that index.
 */
SaddleCertificate certifyFinalSaddle(
    double true_pes_saddle_force, double conv_tol,
    const std::vector<double>& per_image_variance, double variance_envelope);

}  // namespace gpr

#endif  // GPR_ML_SCALEFREETRUSTREGION_H_
