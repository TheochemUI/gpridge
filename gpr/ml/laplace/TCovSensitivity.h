// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_LAPLACE_TCOV_SENSITIVITY_H_
#define GPR_ML_LAPLACE_TCOV_SENSITIVITY_H_

#include <Eigen/Dense>
#include <vector>

#include "../../../data_types/EigenHelpers.h"

namespace gpr {
class GaussianProcessRegression;  // fwd
}

namespace gpr {
namespace laplace {

/// Trainable-covariance Laplace sensitivity cache.
///
/// Precomputes, for each hyperparameter dimension d in theta =
/// (log magn, log ls_1, ..., log ls_nls, log sigma_n), the vector
///
///     z_d = K_star^{-1} * (dK/dtheta_d)|_star * alpha_star
///
/// that appears in the first-order Taylor expansion of alpha(theta_k)
/// around theta*:
///
///     alpha(theta_k) ~= alpha_star - sum_d z_d * Delta theta_d
///
/// SymPy proof of correctness: python/tests/test_sympy_laplace_trainable_cov.py
/// (tests T1-T4; residual bounded by O(||Delta theta||^2)).
///
/// Usage:
///   TCovSensitivity cache;
///   cache.compute(gpr);  // once per outer dimer iter at theta*
///   for each CCD grid point k:
///       auto alpha_k = cache.alphaFor(theta_k);  // O(p * N)
///
/// Invalidation: when training data (R_matrix) grows, theta* moves, or
/// hyperparameters change. The GaussianProcessRegression owner is
/// responsible for calling invalidate() from the appropriate hooks.
class TCovSensitivity {
public:
    TCovSensitivity() = default;

    /// Populate z_d for each of p theta dimensions at the current MAP.
    /// Requires the GPR to be in a post-decompose state (L_star valid,
    /// alpha_star = gpr.a computed). Uses central-difference FD with
    /// epsilon = 1e-4 in log-space.
    ///
    /// Returns false if the GPR state is not usable (missing L, empty
    /// alpha, etc.).
    [[nodiscard]] bool compute(GaussianProcessRegression& gpr);

    /// Is the cache populated and valid?
    [[nodiscard]] bool valid() const noexcept { return valid_; }

    /// Number of cached z_d vectors (= p = nls + 2).
    [[nodiscard]] std::size_t dim() const noexcept { return z_d_.size(); }

    /// Reference alpha_star (immutable snapshot at compute() time).
    const Eigen::VectorXd& alphaStar() const noexcept { return alpha_star_; }

    /// Reference theta_star (immutable snapshot at compute() time).
    const Eigen::VectorXd& thetaStar() const noexcept { return theta_star_; }

    /// Compute alpha(theta_k) via the cached sensitivity vectors.
    /// Returns alpha_star - sum_d z_d * (theta_k - theta_star)_d.
    /// O(p * N) work.
    [[nodiscard]] Eigen::VectorXd alphaFor(const Eigen::VectorXd& theta_k) const;

    /// Reset the cache (no data held after).
    void invalidate() noexcept
    {
        z_d_.clear();
        alpha_star_.resize(0);
        theta_star_.resize(0);
        valid_ = false;
    }

private:
    std::vector<Eigen::VectorXd> z_d_;
    Eigen::VectorXd alpha_star_;
    Eigen::VectorXd theta_star_;
    bool valid_{false};
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_TCOV_SENSITIVITY_H_
