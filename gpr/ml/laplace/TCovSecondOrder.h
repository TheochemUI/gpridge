// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_LAPLACE_TCOV_SECOND_ORDER_H_
#define GPR_ML_LAPLACE_TCOV_SECOND_ORDER_H_

#include <Eigen/Dense>
#include <optional>
#include <vector>

namespace gpr {
class GaussianProcessRegression;  // fwd
}

namespace gpr {
namespace laplace {

/// Analytical closed-form 2nd-order TCOV-INLA correction cache.
///
/// At the MAP hyperparameter theta_star, precomputes the vectors and
/// scalars needed to evaluate the quadratic-in-Delta theta correction
/// to the predictive mean at any query x*:
///
///     m(x*) = mu_MAP(x*)
///           + 0.5 * sum_{ij} (H^{-1})_{ij} * d^2 mu / d theta_i d theta_j (x*)
///
/// with
///
///     d^2 mu / d theta_i d theta_j (x*) =
///           k_{ij}(x*)^T * alpha_star
///         - k_i(x*)^T * z_j  -  k_j(x*)^T * z_i
///         + k_star(x*)^T * beta_{ij}
///
/// SymPy proof: python/tests/test_sympy_laplace_tcov_analytical.py
/// (identities A1-A7; FD cross-check + polarisation proof).
///
/// Required cached quantities, evaluated ONCE at theta_star:
///
///   z_d        = K_star^{-1} * K_d * alpha_star            (p vectors, size N)
///   beta_{ij}  = K_star^{-1} * (K_i z_j + K_j z_i - K_{ij} alpha_star)
///                                                          (p*(p+1)/2 vectors)
///
/// where K_d = dK/dtheta_d|_* and K_{ij} = d^2K/dtheta_i dtheta_j|_* on
/// the full gradient-aware training covariance.
///
/// In log-parameter space theta = (log magn, log ls_1, ..., log ls_nls,
/// log sigma_n), the energy-block identities are:
///
///   Index d -> kernel derivative identity on energy-energy K block:
///     0 (log magn):    K_d = K_smooth
///     1..nls (log ls): K_d = K_smooth * y_d
///                      where y_d(m,n) = (x_m_d - x_n_d)^2 / ls_d^2
///     nls+1 (log sn):  K_d = 2 * sigma_n^2 * I_lik
///
/// The gradient-observation kernel blocks inherit the same `log_magn`
/// and `log_sn` identities trivially (additive structure in magn/sn).
/// For the lengthscale block the chain rule propagates
/// d/d log ls = ls * d/d ls through the block assembly, for which
/// SexpatCF::calculateGradOfCovMatrixWithDerivatives returns the
/// correct K_d vector.
///
/// Usage:
///   TCovSecondOrder cache;
///   if (cache.compute(gpr, H_inv)) {
///       Observation corrected;
///       cache.applyCorrection(gpr, map_prediction, x_star, corrected);
///   }
///
/// Non-copyable, value-semantic. std::optional for partial-population
/// states (e.g., if K is singular at theta_plus_epsilon during setup).
class TCovSecondOrder {
public:
    TCovSecondOrder() = default;

    /// Populate the cache at the current GPR state (after
    /// decomposeCovarianceMatrix at theta_star and alpha = K_star^-1 y).
    /// @param gpr   Configured GPR (must have valid L and a at theta*).
    /// @param H_inv Inverse Hessian (p x p) from the Laplace cache.
    /// @return true on success; false if K_star is singular or hypers
    ///         are invalid (fall back to MAP or to the 1st-order
    ///         TCOV-INLA path).
    [[nodiscard]] bool compute(GaussianProcessRegression& gpr,
                               const Eigen::MatrixXd& H_inv);

    /// Is the cache populated and usable?
    [[nodiscard]] bool valid() const noexcept { return valid_; }

    /// Number of cached dimensions p = nls + 2.
    [[nodiscard]] std::size_t dim() const noexcept { return p_; }

    /// Invalidate (drops all cached vectors).
    void invalidate() noexcept
    {
        valid_ = false;
        z_.clear();
        beta_.clear();
        alpha_star_.resize(0);
        H_inv_.resize(0, 0);
        p_ = 0;
    }

private:
    bool valid_{false};
    std::size_t p_{0};
    Eigen::VectorXd alpha_star_;
    Eigen::MatrixXd H_inv_;
    std::vector<Eigen::VectorXd> z_;                   // size p
    std::vector<Eigen::VectorXd> beta_;                // size p*(p+1)/2, rowmajor i<=j
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_TCOV_SECOND_ORDER_H_
