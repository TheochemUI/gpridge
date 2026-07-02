// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file TrustRadius.h
 * @brief Trust radius for GP surrogate validity.
 *
 * Controls how far the GP surrogate can be trusted by measuring
 * the distance from a candidate point to the nearest training point and
 * clipping displacements that exceed the trust boundary. Atomic callers can
 * switch the distance metric to EMD/RMSD/MAX_1D_LOG with an
 * AtomsConfiguration.
 *
 * Ported from ChemGP (Rust) trust.rs.
 */

#ifndef GPR_ML_TRUSTRADIUS_H_
#define GPR_ML_TRUSTRADIUS_H_

#include <Eigen/Dense>
#include <vector>

#include "../../backend/Macros.h"
#include "../Enums.h"
#include "../../structures/Structures.h"

namespace gpr {

/**
 * @brief Trust radius enforcement for GP surrogate models.
 *
 * Stores training data positions and provides distance queries
 * and displacement clipping relative to a trust radius boundary.
 */
class TrustRadius {
public:
    TrustRadius() = default;

    /**
     * @brief Store training positions for distance queries.
     *
     * @param R_train Matrix of training positions (n_samples x dim).
     *                Each row is one training point.
     */
    void setTrainingData(const EigenMatrix& R_train);

    /**
     * @brief Store atomic metadata for permutation-aware distance metrics.
     */
    void setAtomsConfiguration(const AtomsConfiguration& atoms_config);

    /**
     * @brief Select the atomic distance metric for trust checks.
     *
     * Calling this switches distanceToTraining away from Euclidean vector norm.
     */
    void setDistanceMetric(DistanceMetricType metric);

    /**
     * @brief Minimum Euclidean distance from x_new to any training point.
     *
     * @param x_new Query point
     * @return Minimum distance (infinity if no training data)
     */
    double distanceToTraining(const Eigen::VectorXd& x_new) const;

    /**
     * @brief Check whether x_new is within the trust radius of training data.
     *
     * @param x_new Query point
     * @param radius Trust radius threshold
     * @return True if distanceToTraining(x_new) <= radius
     */
    bool isWithinTrust(const Eigen::VectorXd& x_new, double radius) const;

    /**
     * @brief Clip a displacement to the trust radius boundary.
     *
     * Given a reference point x_ref (typically the nearest training point)
     * and a new point x_new, if the displacement exceeds the trust radius
     * the returned point is scaled back to lie on the boundary (with a
     * 0.95 safety factor matching the Rust implementation).
     *
     * @param x_new Candidate point
     * @param x_ref Reference point (typically nearest training point)
     * @param radius Trust radius
     * @return Clipped point preserving direction from x_ref to x_new
     */
    Eigen::VectorXd clipToTrust(const Eigen::VectorXd& x_new,
                                const Eigen::VectorXd& x_ref,
                                double radius) const;

    /**
     * @brief Project a trial point along a line segment to the trust boundary.
     *
     * The configured distance metric defines the metric ball.  If
     * @p x_trial is outside radius and @p x_current is inside radius, this
     * returns the largest point on the line segment
     * x_current + alpha * (x_trial - x_current), alpha in [0,1], that remains
     * inside the trust set.  For the EMD metric (and the plain Euclidean
     * fallback with no atomic metric configured) alpha is the closed-form
     * certifiedLineStep bound, evaluated once. For RMSD/MAX_1D_LOG, where
     * that Lipschitz certificate is not established, this falls back to
     * mantissa-width bisection.
     *
     * @return true when @p x_projected was moved to a boundary point; false
     *         when no projection was needed or no trusted anchor exists.
     */
    bool projectLineToTrustBoundary(const Eigen::VectorXd& x_current,
                                    const Eigen::VectorXd& x_trial,
                                    double radius,
                                    Eigen::VectorXd& x_projected) const;

    /**
     * @brief Largest certified fraction of the segment x_from -> x_to that
     * stays within the trust radius, without bisection.
     *
     * Along x(t) = x_from + t * (x_to - x_from), the configured distance
     * metric is Lipschitz in t: d(x(t)) <= d(x_from) + t * L(step), where
     * L(step) is the EMD rate max_T (1/|T|) sum_{i in T} ||step_i|| (per-atom
     * triangle inequality, grouped by type exactly as dist_emd) for the EMD
     * metric, or ||step||_2 for the plain Euclidean fallback. Solving
     * d(x(t*)) <= radius for the worst case gives
     * t* = clamp((radius - d(x_from)) / L(step), 0, 1), which is a
     * conservative (never unsafe) certificate: the true boundary may sit
     * further along the segment, since a specific training-row assignment
     * can only move less than the worst-case bound.
     *
     * The certificate only bounds an INCREASE in distance along the
     * segment: when x_from itself is already outside radius, t*
     * evaluates to 0 rather than certifying any recovery. Callers must
     * check distanceToTraining(x_from) <= radius themselves if they need
     * that distinction.
     *
     * Returns 0.0 for RMSD/MAX_1D_LOG (no such rate is established for
     * those metrics), for non-finite radius/distances, or for mismatched
     * x_from/x_to sizes.
     *
     * @return Certified alpha in [0, 1].
     */
    double certifiedLineStep(const Eigen::VectorXd& x_from,
                             const Eigen::VectorXd& x_to,
                             double radius) const;

    /**
     * @brief Indices of the k training points nearest to x_new.
     *
     * Ranks every stored training row by the configured distance
     * metric (EMD/RMSD/MAX_1D_LOG with an AtomsConfiguration, or the
     * Euclidean vector norm otherwise) and returns the indices of the
     * k smallest, sorted ascending so the result is a stable set. The
     * result has min(k, nTraining()) entries; it is empty when there
     * is no training data.
     *
     * @param x_new Query point
     * @param k Neighbourhood size
     * @return Ascending-sorted row indices of the k nearest points
     */
    std::vector<int> kNearestIndices(const Eigen::VectorXd& x_new,
                                     int k) const;

    int nTraining() const { return static_cast<int>(R_train_.rows()); }

private:
    // EMD Lipschitz rate of a displacement: max_T (1/|T|) sum_{i in T}
    // ||step_i||, grouped by atoms_config_.atoms_mov.type the same way
    // Distance::dist_emd groups its cost matrix. Falls back to the whole
    // step's Euclidean norm when the type index does not line up with the
    // step size: by Cauchy-Schwarz, (1/|T|) sum_{i in T} ||step_i|| <=
    // ||step_T||_2 <= ||step||_2 for any |T| >= 1, so the whole-vector norm
    // is always a valid, if looser, upper bound.
    double emdLipschitzRate(const Eigen::VectorXd& step) const;

    EigenMatrix R_train_;  // (n_samples x dim)
    AtomsConfiguration atoms_config_;
    DistanceMetricType metric_ = DistanceMetricType::EMD;
    bool use_atomic_metric_ = false;
    bool has_atoms_config_ = false;
};

}  // namespace gpr

#endif  // GPR_ML_TRUSTRADIUS_H_
