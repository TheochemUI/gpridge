// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_LAPLACE_TCOV_SECOND_ORDER_H_
#define GPR_ML_LAPLACE_TCOV_SECOND_ORDER_H_

#include <Eigen/Core>
#include <cstddef>
#include <vector>

namespace gpr {
class GaussianProcessRegression;  // fwd
struct Observation;               // fwd (from structures/Structures.h)
}  // namespace gpr

namespace gpr {
namespace laplace {

/// Analytical closed-form 2nd-order TCOV-INLA correction cache (partial).
///
/// At the MAP hyperparameter theta_star, precomputes the vectors needed
/// to evaluate the quadratic-in-Delta theta correction to the predictive
/// mean at any query x*:
///
/// \verbatim
///     m(x*) = mu_MAP(x*)
///           + 0.5 * sum_{ij} (H^{-1})_{ij} * d^2 mu / d theta_i d theta_j (x*)
///
/// with
///
///     d^2 mu / d theta_i d theta_j (x*) =
///           k_{ij}(x*)^T * alpha_star
///         - k_i(x*)^T * z_j  -  k_j(x*)^T * z_i
///         + k_star(x*)^T * beta_{ij}
/// \endverbatim
///
/// SymPy proof: python/tests/test_sympy_laplace_tcov_analytical.py
/// (identities A1-A8; A8 is the partial-scope acceptance gate).
///
/// SCOPE: only (log_magn, log_magn) and (log_magn, log_ls_d) pairs are
/// kept. Both (log_ls_d, log_ls_e) and (log_sn, *) are set to zero.
/// The A8 gate shows this captures >= 50% of the full 2nd-order shift
/// when H diagonal on log_ls is >= 10x the entry on log_magn, with
/// sign agreement in the tight-posterior regime. The missed (ls, ls)
/// terms are suppressed by 1/H_ls^2 and dominate only in the broad-
/// posterior regime, which is opposite the post-SCG regime we target.
///
/// Required cached quantities, evaluated ONCE at theta_star:
///
/// \verbatim
///   K_d        = dK / d theta_d at theta_star  for d in {0 (magn), 1..nls
///   (ls)} z_d        = K_star^{-1} * K_d * alpha_star  (m_tr vectors, size
///   m_tr) beta_{0,d} = K_star^{-1} * (K_0 z_d + K_d z_0 - K_d alpha_star)  for
///   d in {0..nls}
///                (beta_{00} = K_star^{-1} * (2 K_0 z_0 - K_0 alpha_star))
///                 using A2: K_{0,0} = K_0 and K_{0,d} = K_d
/// \endverbatim
///
/// m_tr = rows of gpr.R_matrix (= N_tr * (D+1) with gradient observations).
///
/// Non-copyable, value-semantic.
class TCovSecondOrder {
public:
    /// Trust-region cap on the per-component Taylor correction:
    /// applyCorrection writes image1.{E,G} += sign(corr) *
    /// min(abs(corr), kTrustTau * abs(MAP)). With kTrustTau < 1 the
    /// corrected gradient stays in the same hemisphere as MAP --
    /// proven by sympy TR2 in
    /// python/tests/test_sympy_laplace_trust_region.py. Exposed as a
    /// class constant so tests can reference the same value.
    static constexpr double kTrustTau = 0.5;

    TCovSecondOrder() = default;

    /// Populate the cache at the current GPR state (after
    /// decomposeCovarianceMatrix at theta_star and alpha = K_star^-1 y).
    /// @param gpr   Configured GPR (must have valid L and a at theta*).
    /// @param H_inv Inverse Hessian (p x p) from the Laplace cache.
    /// @return true on success; false if K_star is singular or hypers
    ///         are invalid (fall back to MAP or to the 1st-order
    ///         TCOV-INLA path).
    [[nodiscard]] bool compute(const GaussianProcessRegression& gpr,
                               const Eigen::MatrixXd& H_inv);

    /// Apply the partial 2nd-order correction to image1.E and image1.G
    /// per query point. Adds the quadratic shift in-place.
    void applyCorrection(const GaussianProcessRegression& gpr,
                         Observation& image1);

    /// Is the cache populated and usable?
    [[nodiscard]] bool valid() const noexcept
    {
        return valid_;
    }

    /// Number of cached lengthscale dimensions (0..n_ls).
    [[nodiscard]] std::size_t nLs() const noexcept
    {
        return n_ls_;
    }

    /// Invalidate (drops all cached vectors).
    void invalidate() noexcept
    {
        valid_ = false;
        z_.clear();
        beta_.clear();
        beta_full_.clear();
        K_d_.clear();
        K_ij_full_.clear();
        alpha_star_.resize(0);
        H_inv_.resize(0, 0);
        n_ls_ = 0;
    }

private:
    /// Flat index for upper-triangular (i <= j) storage of p_eff x p_eff
    /// symmetric matrices. With p_eff = n_ls_ + 1 entries, the flat
    /// vector has p_eff * (p_eff + 1) / 2 slots. Precondition: i <= j.
    [[nodiscard]] std::size_t ijFlatIndex(std::size_t i,
                                          std::size_t j) const noexcept
    {
        // Row-major upper-triangular flattening: index = i*p_eff - i*(i-1)/2 +
        // (j - i)
        const std::size_t p_eff = n_ls_ + 1;
        return i * p_eff - (i * (i - 1)) / 2 + (j - i);
    }

    /// Assemble first and/or second directional derivative of the
    /// cross-covariance K(R_matrix, x_q) along `dir`. Either output
    /// may be nullptr to skip that assembly. Reads GPR via the public
    /// const accessors (getRMatrix / getRIndices / sexpat_cov_func)
    /// and the const helpers (extractUniqueIndices,
    /// extractCoordinatesByIndex, assignBlockToMatrix), so no friend
    /// access is required.
    static void assembleCrossCovDirectional(
        const GaussianProcessRegression& gpr, const Eigen::MatrixXd& x_q,
        const Eigen::VectorXd& q_ind, const Eigen::VectorXd& dir,
        Eigen::MatrixXd* K_first_out, Eigen::MatrixXd* K_second_out);

    bool valid_{false};
    std::size_t n_ls_{0};         // number of lengthscale dims
    Eigen::VectorXd alpha_star_;  // MAP alpha = K_star^-1 y
    Eigen::MatrixXd H_inv_;       // p x p Hessian inverse
    // K_d for d in {0 (magn), 1..n_ls (ls)}; size (n_ls_ + 1) matrices
    // of shape (m_tr x m_tr) where m_tr = gpr.R_matrix.rows().
    std::vector<Eigen::MatrixXd> K_d_;
    // K_{ij} = d^2 K / d theta_i d theta_j for i, j in {0..n_ls},
    // stored upper-triangular (i <= j). Size p_eff * (p_eff + 1) / 2.
    std::vector<Eigen::MatrixXd> K_ij_full_;
    // z_d = K^{-1} K_d alpha_star for d in {0..n_ls}; size (n_ls_ + 1)
    std::vector<Eigen::VectorXd> z_;
    // beta_{0,d} (legacy partial-scope): size (n_ls_ + 1). Kept for
    // API stability; applyCorrection uses beta_full_.
    std::vector<Eigen::VectorXd> beta_;
    // beta_{ij} = K^{-1} (K_i z_j + K_j z_i - K_{ij} alpha_star)
    // for all i <= j in {0..n_ls}. Upper-triangular, size
    // p_eff * (p_eff + 1) / 2.
    std::vector<Eigen::VectorXd> beta_full_;
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_TCOV_SECOND_ORDER_H_
