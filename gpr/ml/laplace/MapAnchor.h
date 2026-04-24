// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_LAPLACE_MAP_ANCHOR_H_
#define GPR_ML_LAPLACE_MAP_ANCHOR_H_

#include <Eigen/Dense>

#include "../../../data_types/EigenHelpers.h"

namespace gpr {
class GaussianProcessRegression;  // fwd
}

namespace gpr {
namespace laplace {

/// Immutable snapshot of the MAP (theta*) factorisation state:
///   alpha_star = K_star^{-1} y
///   y_train    = L_star * b_star  (reconstructed from GP member state)
///   log_det    = sum log diag(L_star) * 2
///
/// The anchor owns its data by value so subsequent kernel-state
/// mutations during the grid loop don't alter it. Constructed by calling
/// capture(gpr) with the GPR in MAP state (kernel at theta*, L valid,
/// b and a populated by the most recent optimize() / updateModelWithFullData).
///
/// Used by Neumann-warm-start and kernel-identity paths as the stable
/// linearization point around which CCD grid perturbations are applied.
class MapAnchor {
public:
    MapAnchor() = default;

    /// Populate from the GPR's current MAP state. Returns false if the
    /// state is not usable (missing L, empty b, etc.) -- caller should
    /// fall back to the point-MAP predictor.
    [[nodiscard]] bool capture(const GaussianProcessRegression& gpr);

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    const Eigen::VectorXd& alphaStar() const noexcept { return alpha_star_; }
    const Eigen::VectorXd& yTrain() const noexcept { return y_train_; }
    [[nodiscard]] double logDetLStar() const noexcept { return log_det_L_star_; }
    [[nodiscard]] Eigen::Index nRows() const noexcept { return alpha_star_.size(); }

    /// First-order approximation to the log marginal at theta_k given
    /// alpha_k. Uses the MAP log-det for stability under the phi_min
    /// subtraction in the mixture accumulation (the constant cancels
    /// there), so this approximation only affects the absolute phi scale.
    [[nodiscard]] double approximatePhi(const Eigen::VectorXd& alpha_k) const noexcept;

private:
    Eigen::VectorXd alpha_star_;
    Eigen::VectorXd y_train_;
    double log_det_L_star_{0.0};
    bool valid_{false};
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_MAP_ANCHOR_H_
